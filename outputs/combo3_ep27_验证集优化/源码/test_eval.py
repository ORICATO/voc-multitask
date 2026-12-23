import unittest

import numpy as np

from evaluation import ap_for_boxes, average_f1, quantize_boxes


class ComparisonTests(unittest.TestCase):
    def test_empty_class_and_ignored_labels(self):
        labels = np.array([[1, 0], [1, -1], [0, -1]])
        pred = np.array([[1, 1], [0, 0], [1, 0]], dtype=bool)
        np.testing.assert_allclose(average_f1(pred, labels), [2/3, 0])

    def test_greedy_matching_and_unused_gt_policy(self):
        gt = [{"boxes": np.array([[0, 0, 10, 10], [3, 0, 13, 10]]), "labels": np.array([1, 1])}]
        det = [{"boxes": np.array([[0, 0, 10, 10], [1, 0, 11, 10]]), "labels": np.array([1, 1]),
                "scores": np.array([.8, .7])}]
        self.assertAlmostEqual(ap_for_boxes(det, gt)[0], .50)
        self.assertAlmostEqual(ap_for_boxes(det, gt, unmatched=True)[0], 1.)
        self.assertEqual(ap_for_boxes(det, gt)[1], 0.)

    def test_voc_integer_round_trip(self):
        boxes = np.array([[.9, .8, 41.5, 59.9], [22.1, 9.5, 23., 10.]])
        xy, keep = quantize_boxes(boxes, (60, 42))
        np.testing.assert_array_equal(xy[keep], [[0, 0, 42, 60]])
        self.assertEqual(keep.tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
