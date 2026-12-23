import unittest

import numpy as np
import torch

from detection_teacher import DetectionTeacher, score_detections, view_targets, loss_weights


class DetectionTeacherTests(unittest.TestCase):
    def test_exact_voc_geometry_after_horizontal_flip(self):
        boxes = torch.tensor([[2, 1, 21, 10]], dtype=torch.float32)
        geom, targets = view_targets((10, 32), boxes, torch.tensor([20]), True)
        restored = geom.boxes_to_original(targets["boxes"])
        torch.testing.assert_close(restored, torch.tensor([[1., 0., 21., 10.]]))
        self.assertEqual(targets["labels"].tolist(), [20])

    def test_scoring_returns_scalar_and_twenty_ap_values(self):
        truth = {"boxes": np.array([[1., 0., 21., 10.]]), "labels": np.array([20])}
        score, ap = score_detections([{**truth, "scores": np.array([.8])}], [truth])
        self.assertEqual(score, .05)
        self.assertEqual(len(ap), 20)
        self.assertEqual(ap[-1], 1)

    def test_microbatch_normalizers_preserve_course_fcos_loss(self):
        model = DetectionTeacher()
        torch.set_num_threads(2)
        geometry_a, target_a = view_targets((32, 32), torch.tensor([[2, 2, 8, 8]]), torch.tensor([1]), False)
        geometry_b, target_b = view_targets((32, 32), torch.empty((0, 4)), torch.empty(0, dtype=torch.long), False)
        shapes = (80, 40, 20, 10, 5)
        from voc_heads.detection import LevelOutput
        torch.manual_seed(4)
        outputs = tuple(LevelOutput(torch.randn(2, 20, s, s), torch.rand(2, 4, s, s) * 70 + 1,
                                    torch.randn(2, 1, s, s)) for s in shapes)
        geometries = [geometry_a, geometry_b]
        targets = [target_a, target_b]
        full = model.head.losses(outputs, targets, geometries)
        counts = loss_weights(targets, geometries)
        total = counts.sum(axis=0).clip([1, 1e-7])
        parts = []
        for i in range(2):
            batch = tuple(LevelOutput(*(t[i:i+1] for t in level)) for level in outputs)
            parts.append(model.head.losses(batch, targets[i:i+1], geometries[i:i+1]))
        for name, axis in (("focal", 0), ("centerness", 0), ("giou", 1)):
            floor = (1, 1e-7)[axis]
            merged = sum(part[name] * max(count[axis], floor) / total[axis]
                         for part, count in zip(parts, counts, strict=True))
            torch.testing.assert_close(full[name], merged, rtol=2e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
