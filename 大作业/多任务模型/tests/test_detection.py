import math
import unittest

import torch

from voc_heads.detection import DetectionHead, LevelOutput
from voc_heads.geometry import ImageGeometry


def fixture_levels(width=3, batch=1):
    shapes = [(1, width)] + [(1, 1)] * 4
    return tuple(
        LevelOutput(torch.full((batch, 20, h, w), -20.0),
                    torch.full((batch, 4, h, w), 3.0),
                    torch.zeros(batch, 1, h, w))
        for h, w in shapes
    )


def empty_target():
    return {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.head = DetectionHead()
        self.geometry = ImageGeometry((8, 16), (8, 16), (8, 24), (0, 0))

    def test_feature_shapes_positive_pixel_distances_and_gradients(self):
        shapes = [(128, 16, 24), (256, 8, 12), (512, 4, 6), (1024, 2, 3)]
        features = [torch.randn(1, *shape, requires_grad=True) for shape in shapes]
        outputs = self.head(features)
        expected = [(8, 12), (4, 6), (2, 3), (1, 2), (1, 1)]
        self.assertEqual(len(outputs), 5)
        for level, (h, w) in zip(outputs, expected):
            self.assertEqual(level.class_logits.shape, (1, 20, h, w))
            self.assertEqual(level.distances.shape, (1, 4, h, w))
            self.assertEqual(level.centerness_logits.shape, (1, 1, h, w))
            self.assertTrue((level.distances > 0).all())
        geometry = ImageGeometry((64, 96), (64, 96), (64, 96), (0, 0))
        target = {"boxes": torch.tensor([[10., 8., 41., 48.]]), "labels": torch.tensor([20])}
        losses = self.head.losses(outputs, [target], [geometry])
        self.assertEqual(set(losses), {"focal", "giou", "centerness"})
        self.assertTrue(all(x.ndim == 0 and x.isfinite() for x in losses.values()))
        sum(losses.values()).backward()
        for feature in features[1:]:
            self.assertTrue(feature.grad.isfinite().all() and feature.grad.abs().sum() > 0)

    def test_empty_images_contribute_only_valid_background(self):
        outputs = fixture_levels()
        for level in outputs:
            for value in level:
                value.requires_grad_()
        with torch.no_grad():
            outputs[0].class_logits.zero_()
        losses = self.head.losses(outputs, [empty_target()], [self.geometry])
        self.assertAlmostEqual(losses["focal"].item(), 2 * 20 * .75 * .25 * math.log(2), places=5)
        self.assertEqual(losses["giou"].item(), 0.)
        self.assertEqual(losses["centerness"].item(), 0.)
        sum(losses.values()).backward()
        self.assertTrue((outputs[0].class_logits.grad[..., :2] > 0).all())
        self.assertEqual(outputs[0].class_logits.grad[..., 2].abs().sum().item(), 0.)
        self.assertEqual(outputs[1].class_logits.grad.abs().sum().item(), 0.)

    def test_labels_require_integer_dtype_and_voc_foreground_ids(self):
        boxes = torch.tensor([[2., 2., 7., 6.]])
        for labels in (torch.tensor([0]), torch.tensor([21]), torch.tensor([-1]),
                       torch.tensor([2.0]), torch.tensor([1.5]), torch.tensor([True])):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "labels"):
                self.head.losses(fixture_levels(), [{"boxes": boxes, "labels": labels}],
                                 [self.geometry])
        for dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
            target = {"boxes": boxes, "labels": torch.tensor([20], dtype=dtype)}
            self.assertTrue(self.head.losses(fixture_levels(), [target], [self.geometry])["focal"].isfinite())

    def test_rejects_nonfinite_inverted_and_zero_area_target_boxes(self):
        labels = torch.tensor([1])
        for bad_box in ([0., 0., math.nan, 4.], [-math.inf, 0., 4., 4.],
                        [0., 0., 4., math.inf], [5., 0., 4., 4.],
                        [0., 5., 4., 4.], [2., 0., 2., 4.], [0., 3., 4., 3.]):
            with self.subTest(box=bad_box), self.assertRaisesRegex(ValueError, "boxes"):
                target = {"boxes": torch.tensor([bad_box]), "labels": labels}
                self.head.losses(fixture_levels(), [target], [self.geometry])

    def test_pixel_giou_and_center_target_at_an_off_center_point(self):
        geometry = ImageGeometry((8, 8), (8, 8), (8, 24), (0, 0))
        target = {"boxes": torch.tensor([[2., 2., 8., 6.]]), "labels": torch.tensor([20])}
        outputs = fixture_levels()
        outputs[0].class_logits[0, 19, 0, 0] = 0.
        outputs[0].distances[0, :, 0, 0] = torch.tensor([2., 2., 4., 2.])
        outputs[0].centerness_logits[0, 0, 0, 0] = math.log(3)
        losses = self.head.losses(outputs, [target], [geometry])
        self.assertAlmostEqual(losses["focal"].item(), .25 * .25 * math.log(2), places=6)
        self.assertAlmostEqual(losses["giou"].item(), 0., places=6)
        center = math.sqrt(.5)
        self.assertAlmostEqual(losses["centerness"].item(),
                               -center * math.log(.75) - (1 - center) * math.log(.25), places=6)
        outputs[0].distances[0, :, 0, 0] *= 2
        self.assertAlmostEqual(self.head.losses(outputs, [target], [geometry])["giou"].item(),
                               .75, places=6)

    def test_giou_enclosure_and_weighted_normalization_under_autocast(self):
        boxes = torch.tensor([[2., 2., 8., 6.], [10., 2., 14., 6.]])
        target = {"boxes": boxes, "labels": torch.tensor([2, 20])}
        outputs = fixture_levels()
        outputs[0].distances[0, :, 0, 0] = torch.tensor([1., 4., 2., 4.])
        outputs[0].distances[0, :, 0, 1] = torch.tensor([2., 2., 2., 2.])
        outputs = tuple(LevelOutput(*(t.bfloat16() for t in level)) for level in outputs)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            losses = self.head.losses(outputs, [target], [self.geometry])
        center = math.sqrt(.5)
        expected = (1 - 12 / 36 + (48 - 36) / 48) * center / (center + 1)
        self.assertAlmostEqual(losses["giou"].item(), expected, places=6)
        self.assertTrue(all(value.dtype == torch.float32 for value in losses.values()))

    def test_threshold_classwise_nms_padding_and_inverse_transform(self):
        geometry = ImageGeometry((4, 8), (8, 16), (8, 24), (0, 0), flipped=True)
        outputs = fixture_levels()
        level = outputs[0]
        level.distances[0, :, 0, 0] = torch.tensor([8., 4., 10., 4.])
        level.distances[0, :, 0, 1] = torch.tensor([16., 4., 2., 4.])
        level.class_logits[0, 19, 0, :2] = torch.tensor([6., 4.])
        level.class_logits[0, 1, 0, 0] = 3.
        level.class_logits[0, 8, 0, 0] = -1.
        level.class_logits[0, 12, 0, 2] = 20.
        result, = self.head.predict(outputs, [geometry], score_threshold=.5)
        self.assertEqual(result["labels"].tolist(), [20, 2])
        want = torch.tensor([[1., 0., 8., 4.]]).expand(2, 4)
        torch.testing.assert_close(result["boxes"], want)
        torch.testing.assert_close(result["scores"], (.5 * torch.tensor([6., 3.]).sigmoid()).sqrt())
        nothing, = self.head.predict(outputs, [geometry], score_threshold=.99)
        self.assertEqual(nothing["boxes"].shape, (0, 4))
        self.assertEqual(nothing["labels"].dtype, torch.long)

    def test_output_is_limited_to_100_sorted_detections_per_image(self):
        outputs = fixture_levels(width=8, batch=2)
        outputs[0].class_logits[0] = torch.linspace(-1, 4, 160).view(20, 1, 8)
        geometry = ImageGeometry((8, 64), (8, 64), (8, 64), (0, 0))
        first, second = self.head.predict(outputs, [geometry, geometry])
        self.assertEqual(first["scores"].numel(), 100)
        self.assertTrue((first["scores"][:-1] >= first["scores"][1:]).all())
        self.assertEqual(second["scores"].numel(), 0)

    def test_candidates_are_limited_independently_on_each_pyramid_level(self):
        width = 1001
        outputs = fixture_levels(width=width)
        # 1000 higher-scoring P3 points predict the same box. The next score
        # predicts a distinct box, which must be discarded *before* NMS.
        xy = (torch.arange(1000) + .5) * 8
        outputs[0].class_logits[0, 0, 0, :1000] = 4
        outputs[0].class_logits[0, 0, 0, 1000] = 2
        outputs[0].distances[0, 0, 0, :1000] = xy
        outputs[0].distances[0, 2, 0, :1000] = 8000 - xy
        # A lower-scoring P4 detection still qualifies for its own per-level top-k.
        outputs[1].class_logits[0, 1, 0, 0] = 1
        size = (16, width * 8)
        geometry = ImageGeometry(size, size, size, (0, 0))
        result, = self.head.predict(outputs, [geometry])
        self.assertEqual(result["labels"].tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
