import unittest

import numpy as np
import torch

from sweep_core import apply_parameters, background_mask, prepare_ranked_ap, ranked_ap
from metrics import detection_map


class SweepTest(unittest.TestCase):
    def test_cached_ap_matches_course_matcher_with_ties_and_duplicates(self):
        boxes = [
            {"boxes": np.array([[0, 0, 4, 4], [0, 0, 4, 4], [4, 4, 6, 6]]), "labels": np.array([1, 1, 2])},
            {"boxes": np.array([[1, 1, 5, 5], [0, 0, 4, 4]]), "labels": np.array([1, 1])},
            {"boxes": np.empty((0, 4)), "labels": np.empty(0, dtype=np.int64)},
        ]
        truth = [
            {"boxes": np.array([[0, 0, 4, 4], [4, 4, 6, 6]]), "labels": np.array([1, 2])},
            {"boxes": np.array([[1, 1, 5, 5]]), "labels": np.array([1])},
            {"boxes": np.array([[1, 1, 5, 5]]), "labels": np.array([3])},
        ]
        rankings = prepare_ranked_ap(boxes, truth)
        for scores in (
            [np.array([.5, .5, .7]), np.array([.5, .5]), np.array([])],
            [np.array([.9, .8, .03]), np.array([.2, .95]), np.array([])],
        ):
            expected, _ = detection_map([dict(row, scores=s) for row, s in zip(boxes, scores)], truth)
            self.assertAlmostEqual(ranked_ap(rankings, scores), expected, places=14)

    def test_background_tie_chooses_background(self):
        bg = torch.tensor([[2.0, 1.0, 1.1]])
        foreground = torch.tensor([[2.0, 2.0, 1.0]])
        classes = torch.tensor([[5, 3, 10]])
        joined = background_mask(bg, foreground, classes)
        torch.testing.assert_close(joined, torch.tensor([[0, 3, 0]], dtype=torch.uint8))

    def test_weight_changes_apply_to_ik29_own_parameters_only(self):
        state = {
            "heads.detection.scales": torch.tensor([1.01, 1.02, 0.98, 1.0, 1.03]),
            "heads.segmentation.classifier.bias": torch.arange(21, dtype=torch.float32),
            "other.tensor": torch.ones(3),
        }
        scale_delta = (-.01, 0.0, .03, -.02, .01)
        result = apply_parameters(state, -.125, scale_delta)
        torch.testing.assert_close(result["heads.detection.scales"],
                                   state["heads.detection.scales"] + torch.tensor(scale_delta))
        self.assertEqual(float(result["heads.segmentation.classifier.bias"][0]), -.125)
        self.assertEqual(float(state["heads.segmentation.classifier.bias"][0]), 0.0)
        torch.testing.assert_close(result["heads.segmentation.classifier.bias"][1:],
                                   state["heads.segmentation.classifier.bias"][1:])
        self.assertIs(result["other.tensor"], state["other.tensor"])


if __name__ == "__main__":
    unittest.main()
