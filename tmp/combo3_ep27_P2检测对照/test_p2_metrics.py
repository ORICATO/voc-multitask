import unittest

import numpy as np

from p2_metrics import match_ground_truth, small_targets


class CoverageMetricsTests(unittest.TestCase):
    def test_duplicates_do_not_match_second_choice(self):
        labels = np.array([4, 4])
        target = {"boxes": np.array([[0, 0, 20, 20], [5, 0, 25, 20]], dtype=np.float32), "labels": labels}
        pred = {"boxes": np.array([[0, 0, 20, 20], [1, 0, 21, 20]], dtype=np.float32), "labels": labels,
                "scores": np.array([.9, .8])}
        self.assertEqual(match_ground_truth(pred, target).tolist(), [True, False])

    def test_respects_classes_and_stable_score_order(self):
        target = {"boxes": np.array([[0, 0, 20, 20]], dtype=np.float32), "labels": np.array([4])}
        pred = {"boxes": np.array([[0, 0, 20, 20], [0, 0, 20, 20]], dtype=np.float32),
                "labels": np.array([5, 4]), "scores": np.array([.9, .8])}
        self.assertEqual(match_ground_truth(pred, target).tolist(), [True])
        pred["labels"][1] = 5
        self.assertEqual(match_ground_truth(pred, target).tolist(), [False])

    def test_empty_images_and_normalized_small_targets(self):
        empty = {"boxes": np.empty((0, 4)), "labels": np.empty(0, dtype=int), "scores": np.empty(0)}
        self.assertEqual(len(match_ground_truth(empty, empty)), 0)
        boxes = np.array([[0, 0, 31, 31], [0, 0, 32, 32], [0, 0, 31, 40]])
        self.assertEqual(small_targets(boxes, (512, 512)).tolist(), [True, False, False])
        self.assertEqual(small_targets(boxes, (768, 1024)).tolist(), [True, True, True])


if __name__ == "__main__":
    unittest.main()
