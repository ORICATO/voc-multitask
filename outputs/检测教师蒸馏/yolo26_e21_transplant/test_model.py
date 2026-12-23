"""CPU model-contract tests. Put the course _train directory on PYTHONPATH."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from voc_heads import MultiTaskHeads
from voc_heads.geometry import ImageGeometry

from transplant_model import build_model, verify_transfer, VOC_COCO


class FixtureBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(nn.Conv2d(3, c, 1) for c in (128, 256, 512, 1024))

    def forward(self, image):
        return [layer(torch.nn.functional.avg_pool2d(image, stride))
                for layer, stride in zip(self.stages, (4, 8, 16, 32))]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.base = SimpleNamespace(backbone=FixtureBackbone(), heads=MultiTaskHeads())
        cls.image = torch.randn(1, 3, 64, 64)
        cls.geo = ImageGeometry.letterbox((60, 90), (64, 64))

    def test_base_and_fcos3_share_exact_first_three_levels(self):
        base = build_model("base", self.base, None).eval()
        f3 = build_model("fcos3", self.base, None).eval()
        with torch.no_grad():
            native = base(self.image, [self.geo])
            short = f3(self.image, [self.geo])
            self.assertEqual(len(short["detection"]), 3)
            for full, truncated in zip(native["detection"], short["detection"]):
                for x, y in zip(full, truncated):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            for name in ("segmentation", "classification"):
                self.assertTrue(torch.equal(native[name], short[name]))
            self.assertIn("mask", f3.predict(short, [self.geo])[0])
        f3.configure_training(1)
        self.assertFalse(any(p.requires_grad for p in f3.heads.detection.lateral.parameters()))
        self.assertTrue(f3.heads.detection.scales.requires_grad)
        f3.configure_training(2)
        self.assertTrue(all(p.requires_grad for p in f3.heads.detection.parameters()))
        raw, _ = f3.detect_train(f3.features(self.image))
        loss = f3.detection_loss(raw, [dict(geometry=self.geo, boxes=torch.tensor([[3., 12., 50., 49.]]),
                                             labels=torch.tensor([8]))])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_fcos3_large_box_assigned_to_last_level(self):
        model = build_model("fcos3", self.base, None)
        from voc_heads.assignment import assign_points
        point = torch.tensor([[250., 250.]])
        match, _ = assign_points(point, torch.tensor([32.]), torch.tensor([True]),
                                 torch.tensor([[0., 0., 500., 500.]]), torch.tensor([1]),
                                 boundaries=model.heads.detection.boundaries)
        self.assertEqual(match.item(), 0)

    def test_yolo_transfer_freeze_and_criterion(self):
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import YAML
        from ultralytics.utils.checks import check_yaml
        donor = DetectionModel("yolo26l.yaml", verbose=False).eval()
        donor.names = YAML.load(check_yaml("coco.yaml"))["names"]
        for arm in ("head", "neck"):
            with self.subTest(arm=arm):
                model = build_model(arm, self.base, donor).eval()
                proof = verify_transfer(donor, model, self.image)
                self.assertTrue(proof["passed"])
                self.assertEqual(len(set(VOC_COCO)), 20)
                groups = model.configure_training(1)
                self.assertTrue(all(g["lr"] == 3e-4 for g in groups))
                detector = model.heads.detection
                self.assertEqual({id(p) for g in groups for p in g["params"]},
                                 {id(p) for p in detector.adapters.parameters()})
                if arm == "neck":
                    square = detector.adapters[1]
                    self.assertTrue(torch.equal(square.weight[:, :, 0, 0], torch.eye(512)))
                    self.assertEqual(torch.count_nonzero(square.bias).item(), 0)
                model.train()
                self.assertFalse(model.backbone.training)
                self.assertTrue(all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d)))
                groups = model.configure_training(2)
                self.assertEqual(set(g["lr"] for g in groups), {1e-4, 3e-5})
                raw, taps = model.detect_train(model.features(self.image))
                self.assertEqual(len(taps), 3)
                loss = model.detection_loss(raw, [dict(geometry=self.geo, boxes=torch.tensor([[5., 10., 49., 50.]]),
                                                     labels=torch.tensor([11]))])
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                model.eval()
                with torch.no_grad():
                    native = model.predict(model(self.image, [self.geo]), [self.geo])
                self.assertEqual(native[0]["boxes"].shape[1], 4)

    def test_strict_deployment_rebuild_accepts_numeric_class_names_and_does_not_store_donor(self):
        from ultralytics.nn.tasks import DetectionModel
        torch.manual_seed(101)
        donor = DetectionModel("yolo26l.yaml", verbose=False).eval()
        model = build_model("neck_kd", self.base, donor).eval()
        reference = model.state_dict()
        self.assertFalse(any("one2one" in k for k in reference))
        donor_ptrs = {p.data_ptr() for p in donor.parameters()}
        self.assertFalse(any(p.data_ptr() in donor_ptrs for p in model.parameters()))
        torch.manual_seed(102)
        fresh_template = DetectionModel("yolo26l.yaml", verbose=False).eval()
        replay = build_model("neck_kd", self.base, fresh_template).eval()
        replay.load_state_dict(reference, strict=True)
        with torch.no_grad():
            a = model(self.image, [self.geo])
            b = replay(self.image, [self.geo])
        self.assertTrue(torch.equal(a["detection"][0], b["detection"][0]))


if __name__ == "__main__":
    unittest.main()
