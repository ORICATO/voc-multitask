import unittest

import numpy as np

from case_metrics import compare_flag, classification_case, detection_case, segmentation_case


class CaseTests(unittest.TestCase):
    def test_strict_classification_ignores_difficult_labels(self):
        labels = np.zeros(20, dtype=int)
        labels[:3] = [1, -1, 0]
        predicted = np.zeros(20, dtype=bool)
        predicted[[0, 2]] = True
        self.assertTrue(classification_case(predicted, labels)["pass"])
        predicted[0] = False
        self.assertEqual(classification_case(predicted, labels)["missed"], ["aeroplane"])

    def test_detection_requires_all_targets_and_no_extra_confident_box(self):
        boxes = np.array([[0, 0, 20, 20], [3, 0, 23, 20]])
        gt = {"boxes": boxes[:1], "labels": np.array([4])}
        output = {"boxes": boxes, "labels": np.array([4, 4]), "scores": np.array([.8, .51])}
        self.assertEqual(detection_case(output, gt)["fp"], 1)
        self.assertFalse(detection_case(output, gt)["pass"])
        output["scores"][1] = .49
        self.assertTrue(detection_case(output, gt)["pass"])

    def test_foreground_iou_excludes_ignore_and_background_from_average(self):
        gt = np.array([[8, 8, 0, 255]])
        model = np.array([[8, 0, 0, 8]])
        found = segmentation_case(model, gt)
        self.assertEqual(found["foreground_iou"], .5)
        self.assertTrue(found["pass"])
        model[0, 0] = 0
        self.assertEqual(segmentation_case(model, gt)["foreground_iou"], 0.)
        self.assertEqual(compare_flag(False, True), "E27_only")
        self.assertEqual(compare_flag(True, False), "E21_only")
        self.assertEqual(compare_flag(True, True), "both")


if __name__ == "__main__":
    unittest.main()
