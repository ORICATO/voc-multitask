import unittest

import numpy as np
import torch
from torch import nn

from student_full import (FeatureAdapters, batch_plan, learning_rate_factor,
                          pack_guide, feature_distance)


class StudentTests(unittest.TestCase):
    def test_batch_plan_replays_and_keeps_tail(self):
        ids = [f"VOC_{i}" for i in range(1258)]
        result = batch_plan(ids, seed=42, epoch=1, batch_size=8)
        self.assertEqual(result, batch_plan(ids, seed=42, epoch=1, batch_size=8))
        self.assertNotEqual(result, batch_plan(ids, seed=42, epoch=2, batch_size=8))
        self.assertEqual(len(result), 158)
        self.assertEqual(len(result[-1]), 2)
        self.assertEqual(sorted(index for batch in result for index, _ in batch), list(range(1258)))

    def test_schedule_has_three_warm_up_epochs_and_cosine(self):
        self.assertAlmostEqual(learning_rate_factor(1), 1 / 3)
        self.assertAlmostEqual(learning_rate_factor(2), 2 / 3)
        self.assertAlmostEqual(learning_rate_factor(3), 1.0)
        self.assertGreater(learning_rate_factor(4), learning_rate_factor(25))
        self.assertGreater(learning_rate_factor(25), learning_rate_factor(50))

    def test_pack_weights_objects_across_levels_and_empty_images(self):
        def det(indices, objects, channels):
            return (np.asarray(indices, dtype=np.int32), np.asarray(objects, dtype=np.int32),
                    np.ones((len(indices), channels), dtype=np.float16))
        cls = np.ones(1024, dtype=np.float16)
        guide = {"cls": cls, "seg": (np.asarray([0, 3]), np.ones((2, 128), dtype=np.float16)),
                 "det": {0: det([0, 1, 2], [4, 4, 8], 256), 1: det([1], [4], 512)}}
        empty = {"cls": cls, "seg": (np.empty(0, dtype=np.int32), np.empty((0, 128), dtype=np.float16)),
                 "det": {0: det([], [], 256), 1: det([], [], 512)}}
        packed = pack_guide([guide, empty])
        torch.testing.assert_close(packed["seg"]["weights"], torch.tensor([.25, .25]))
        torch.testing.assert_close(packed["p3"]["weights"], torch.tensor([1 / 12, 1 / 12, .25]))
        torch.testing.assert_close(packed["p4"]["weights"], torch.tensor([1 / 12]))
        self.assertEqual(packed["cls"].shape, (2, 1024))

    def test_gradients_from_each_adapter(self):
        adapters = FeatureAdapters()
        tensors = {"cls": torch.rand(1, 1024, requires_grad=True)}
        for key in ("seg", "p3", "p4"):
            tensors[key] = torch.rand(1, 128, 2, 2, requires_grad=True)
        def sparse(channels):
            return {"images": torch.tensor([0]), "points": torch.tensor([3]),
                    "teacher": torch.ones(1, channels, dtype=torch.float16),
                    "weights": torch.ones(1)}
        guide = {"cls": torch.ones(1, 1024, dtype=torch.float16), "seg": sparse(128),
                 "p3": sparse(256), "p4": sparse(512)}
        losses = adapters(tensors, guide)
        self.assertEqual(set(losses), {"cls", "seg", "det"})
        sum(losses.values()).backward()
        for activation in tensors.values():
            self.assertGreater(activation.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is not None for parameter in adapters.parameters()))

    def test_distance_is_squared_l2_after_normalization_fp32(self):
        a = torch.tensor([[2., 0.], [1., 1.]], dtype=torch.float16, requires_grad=True)
        b = torch.tensor([[0., 4.], [2., 2.]], dtype=torch.float16)
        result = feature_distance(a, b)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, torch.tensor([2., 0.]), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
