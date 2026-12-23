import unittest

import numpy as np

from fusion import class_features, classify, decode, mask_ratio, vote_coordinates


class EvidenceTests(unittest.TestCase):
    def test_support_uses_only_the_claimed_class(self):
        mask = np.array([[1, 1], [1, 1]], dtype=np.uint8)
        boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2]], dtype=np.float32)
        self.assertEqual(mask_ratio(mask, boxes, np.array([1, 2])).tolist(), [1., 0.])

    def test_stock_gate_keeps_plant_exception(self):
        row = {"shape": (8, 8), "mask": np.zeros((8, 8), dtype=np.uint8), "p": np.zeros(20)}
        det = {"boxes": np.array([[0., 0., 6., 6.], [0., 0., 6., 6.]]),
               "labels": np.array([2, 16]), "scores": np.array([.60, .60])}
        info = class_features(row, det)
        np.testing.assert_array_equal(np.flatnonzero(classify(info, {})), [15])

    def test_vote_is_same_class_and_does_not_change_singleton(self):
        pool = {"boxes": np.array([[1., 1., 6., 6.], [0., 1., 6., 6.], [0., 0., 4., 4.]]),
                "labels": np.array([1, 1, 3]), "scores": np.array([.95, .75, .9])}
        det = {k: v[[0, 2]] for k, v in pool.items()}
        voted = vote_coordinates(det, pool, .55, 2., 1.)
        self.assertTrue(0 < voted[0, 0] < 1)
        np.testing.assert_array_equal(voted[1], det["boxes"][1])

    def test_joint_display_never_changes_raw_detection_scores(self):
        row = {"shape": (8, 8), "p": np.zeros(20), "mask": np.zeros((8, 8), dtype=np.uint8),
               "boxes": np.array([[0., 0., 6., 6.]]), "labels": np.array([1]),
               "scores": np.array([.8]), "level": np.array([0])}
        det = decode(row)
        self.assertAlmostEqual(float(det["scores"][0]), .8)


if __name__ == "__main__":
    unittest.main()
