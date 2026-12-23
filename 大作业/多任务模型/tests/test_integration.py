"""Public API tests, including independently read course annotations."""
import os
import unittest
from pathlib import Path
from xml.etree import ElementTree

import torch
from PIL import Image

from voc_heads import ImageGeometry, MultiTaskHeads, VOC_CLASSES
from audit_assignment import audit


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("VOC_DATA_ROOT", ROOT / "VOCdataset"))
GROUP = ROOT / "小组方案与划分" / "划分"
IDS = ("2008_000578", "2008_005245")


def read_annotation(image_id):
    """Test fixture reader. Apply synchronized resize/flip/pad to original annotations."""
    base = DATA_ROOT / "trainval"
    with Image.open(base / "trainval_images" / f"{image_id}.jpg") as image:
        width, height = image.size
    geom = ImageGeometry.letterbox((height, width), flipped=image_id == IDS[0])
    cls = []
    for name in VOC_CLASSES:
        path = base / "trainval_classification" / f"{name}_trainval.txt"
        entries = dict(line.split() for line in path.read_text().splitlines() if line.strip())
        cls.append(int(entries[image_id]))
    tree = ElementTree.parse(base / "trainval_annotations" / f"{image_id}.xml")
    boxes, labels = [], []
    for obj in tree.findall("object"):
        box = obj.find("bndbox")
        boxes.append([int(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")])
        labels.append(VOC_CLASSES.index(obj.findtext("name")) + 1)
    with Image.open(base / "trainval_segmentations" / f"{image_id}.png") as pil:
        original = torch.frombuffer(bytearray(pil.tobytes()), dtype=torch.uint8).reshape(height, width)
        rh, rw = geom.resized_size
        resized = pil.resize((rw, rh), Image.Resampling.NEAREST)
        if geom.flipped:
            resized = resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas = Image.new("L", geom.canvas_size[::-1], 255)
        index_image = Image.frombytes("L", (rw, rh), resized.tobytes())
        canvas.paste(index_image, geom.pad_xy)
        mask = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8).reshape(geom.canvas_size)
    target = dict(class_labels=torch.tensor(cls), boxes=geom.voc_boxes_to_canvas(torch.tensor(boxes)),
                  labels=torch.tensor(labels), mask=mask)
    return geom, target, original


def features_for(canvas, batch=1):
    h, w = canvas
    return tuple(torch.randn(batch, channels, h // stride, w // stride, requires_grad=True)
                 for channels, stride in zip((128, 256, 512, 1024), (4, 8, 16, 32)))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(546)
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_feature_contract_rejects_reversed_order(self):
        heads = MultiTaskHeads()
        geom = ImageGeometry.letterbox((51, 60), (64, 64))
        with self.assertRaisesRegex(ValueError, "C2"):
            heads(tuple(reversed(features_for((64, 64)))), [geom])

    @unittest.skipUnless((DATA_ROOT / "trainval").is_dir() and (GROUP / "train_ids.txt").is_file(),
                         "requires the course dataset and group training split")
    def test_training_split_point_counts(self):
        counts = audit(DATA_ROOT, GROUP / "train_ids.txt")
        self.assertEqual((counts["images"], counts["boxes"], counts["covered_boxes"]),
                         (1258, 2637, 2633))
        self.assertEqual(counts["positive_points_by_level"],
                         {"P3": 4983, "P4": 7514, "P5": 8861, "P6": 3957, "P7": 715})

    def test_joint_empty_and_all_ignored(self):
        heads = MultiTaskHeads()
        geom = ImageGeometry.letterbox((50, 60), (64, 64))
        features = features_for((64, 64))
        out = heads(features, [geom])
        target = dict(class_labels=torch.zeros(20), boxes=torch.zeros(0, 4),
                      labels=torch.empty(0, dtype=torch.long),
                      mask=torch.full((64, 64), 255, dtype=torch.uint8))
        losses = heads.compute_losses(out, [target], [geom])
        for name in ("classification", "segmentation", "giou", "centerness"):
            self.assertEqual(losses[name].item(), 0.)
        self.assertGreater(losses["focal"].item(), 0.)
        torch.testing.assert_close(losses["total"], losses["focal"])
        losses["total"].backward()
        self.assertTrue(all(f.grad is not None and f.grad.isfinite().all() for f in features))
        pred = heads.predict(out, [geom], score_threshold=1.)[0]
        self.assertEqual(tuple(pred["boxes"].shape), (0, 4))
        self.assertEqual(tuple(pred["mask"].shape), (50, 60))

    @unittest.skipUnless((DATA_ROOT / "trainval").is_dir(), "set VOC_DATA_ROOT for real VOC samples")
    def test_course_supervision_and_joint_training_step(self):
        if (GROUP / "train_ids.txt").exists():
            train_ids = set((GROUP / "train_ids.txt").read_text(encoding="utf-8-sig").split())
            self.assertTrue(set(IDS) <= train_ids)
        g1, t1, raw1 = read_annotation(IDS[0])
        g2, t2, raw2 = read_annotation(IDS[1])
        chair, person = VOC_CLASSES.index("chair") + 1, VOC_CLASSES.index("person") + 1
        self.assertEqual(t1["class_labels"][chair-1].item(), 0)
        self.assertIn(chair, t1["labels"].tolist())
        self.assertEqual((raw1 == chair).sum().item(), 10458)
        self.assertEqual(t2["class_labels"][person-1].item(), -1)
        self.assertNotIn(person, t2["labels"].tolist())
        self.assertEqual((raw2 == person).sum().item(), 8480)

        geoms, targets = [g1, g2], [t1, t2]
        features = features_for((512, 512), batch=2)
        heads = MultiTaskHeads()
        out = heads(features, geoms)
        losses = heads.compute_losses(out, targets, geoms)
        for key in ("classification", "segmentation", "focal", "giou", "centerness"):
            self.assertGreater(losses[key].item(), 0., key)
        torch.testing.assert_close(losses["total"], losses["classification"] +
                                   losses["detection"] + losses["segmentation"])
        cls_grads, = torch.autograd.grad(losses["classification"], out["classification"],
                                         retain_graph=True)
        self.assertEqual(cls_grads[0, chair - 1].item(), 0.)
        self.assertGreater(cls_grads[1, person - 1].item(), 0.)

        losses["total"].backward()
        for f in features:
            self.assertTrue(torch.isfinite(f.grad).all() and f.grad.abs().sum() > 0)
        for head in (heads.classification, heads.detection, heads.segmentation):
            grads = [p.grad for p in head.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))

        predictions = heads.predict(out, geoms, score_threshold=0.1)
        for pred, geom in zip(predictions, geoms):
            self.assertEqual(pred["class_probabilities"].shape, (20,))
            self.assertEqual(pred["class_present"].dtype, torch.bool)
            self.assertEqual(tuple(pred["mask"].shape), geom.original_size)
            self.assertEqual(pred["mask"].dtype, torch.uint8)
            self.assertLessEqual(pred["mask"].max().item(), 20)
            h, w = geom.original_size
            self.assertTrue((pred["boxes"] >= 0).all())
            self.assertTrue((pred["boxes"][:, 2:] <= torch.tensor([w, h])).all())


if __name__ == "__main__":
    unittest.main()

