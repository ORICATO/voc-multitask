import unittest

import numpy as np
import torch

from suppression import box_matches, select_boxes
from voc_kd_inputs.voc_heads.detection import _classwise_nms


class SuppressionTests(unittest.TestCase):
    def test_hard_nms_matches_stock_on_mixed_classes_and_ties(self):
        rng = np.random.default_rng(42)
        tl = rng.integers(0, 100, (400, 2))
        boxes = np.c_[tl, tl + rng.integers(10, 90, (400, 2))].astype(np.float32)
        scores = rng.integers(1, 10, 400).astype(np.float32) / 10
        labels = rng.integers(1, 5, 400)
        for threshold in (.50, .55, .60):
            expected = _classwise_nms(torch.from_numpy(boxes), torch.from_numpy(scores),
                                      torch.from_numpy(labels), threshold, 100).numpy()
            keep, confidence = select_boxes(boxes, scores, labels, threshold)
            np.testing.assert_array_equal(keep, expected)
            np.testing.assert_array_equal(confidence, scores[expected])

    def test_soft_decay_resorts_and_applies_floor(self):
        boxes = np.array([[0, 0, 20, 20], [1, 0, 21, 20], [50, 0, 70, 20]], dtype=np.float32)
        scores = np.array([.90, .80, .50], dtype=np.float32)
        labels = np.ones(3, dtype=np.int64)
        keep, decayed = select_boxes(boxes, scores, labels, .60, floor=.05, soft=True)
        self.assertEqual(keep.tolist(), [0, 2, 1])
        self.assertAlmostEqual(float(decayed[-1]), .8 * (1 - 19 / 21), places=6)
        keep, _ = select_boxes(boxes, scores, labels, .60, floor=.10, soft=True)
        self.assertEqual(keep.tolist(), [0, 2])

    def test_duplicate_is_a_second_same_class_match(self):
        boxes = np.array([[0, 0, 20, 20], [1, 0, 21, 20], [0, 0, 20, 20]], dtype=np.float32)
        prediction = {"boxes": boxes, "labels": np.array([2, 2, 3]), "scores": np.array([.9, .8, .7])}
        truth = {"boxes": boxes[:1], "labels": np.array([2])}
        hits, fp, dup = box_matches(prediction, truth, floor=.5)
        self.assertEqual((hits.tolist(), fp, dup), ([True], 2, 1))


if __name__ == "__main__":
    unittest.main()
