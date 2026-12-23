import unittest

import numpy as np
import torch

from det_teacher import (
    VOC_TO_COCO, detection_windows, letterbox_geometry, map_train_targets, masked_bce,
    restrict_predictions, restore_boxes, set_voc_class_loss, lr_factor,
)


class TeacherTests(unittest.TestCase):
    def test_masked_bce_backwards_supervises_only_voc(self):
        x = torch.zeros(2, 4, 80, requires_grad=True)
        y = torch.zeros_like(x)
        y[..., VOC_TO_COCO[0]] = 1
        masked_bce(x, y).sum().backward()
        self.assertEqual(torch.count_nonzero(x.grad[..., VOC_TO_COCO]).item(), 2 * 4 * 20)
        self.assertTrue(torch.all(x.grad[..., 79] == 0))
        self.assertTrue(torch.all(x.grad[..., VOC_TO_COCO[0]] < 0))

    def test_both_end_to_end_branches_are_masked(self):
        class FakeLoss:
            nc = 80
            bce = None

        class FakeDual:
            one2one = FakeLoss()
            one2many = FakeLoss()

        dual = FakeDual()
        set_voc_class_loss(dual)
        self.assertIs(dual.one2one.bce, masked_bce)
        self.assertIs(dual.one2many.bce, masked_bce)

    def test_mask_before_nms_demotes_nonsupervised_dominant_category(self):
        raw = torch.zeros(1, 84, 3)
        raw[:, 4 + 79] = 0.97
        raw[:, 4 + VOC_TO_COCO[1]] = 0.65
        subset = restrict_predictions(raw)
        self.assertEqual(tuple(subset.shape), (1, 24, 3))
        torch.testing.assert_close(subset[:, 4:].max(1).values, torch.full((1, 3), 0.65))
        self.assertTrue(torch.all(subset[:, 4:].argmax(1) == 1))

    def test_voc_indices_resize_flip_and_round_trip(self):
        size = (317, 501)
        resized, pad = letterbox_geometry(size)
        self.assertEqual(resized, (526, 832))
        self.assertEqual(pad, (0, 153))
        boxes = np.array([[10, 23, 45, 80]], dtype=np.float32)
        labels = np.array([3], dtype=np.int64)
        normal, classes = map_train_targets(boxes, labels, size, resized, pad, False)
        flipped, _ = map_train_targets(boxes, labels, size, resized, pad, True)
        self.assertEqual(classes.item(), VOC_TO_COCO[2])
        self.assertAlmostEqual(normal[0, 0] + flipped[0, 0], 1, places=6)
        xywh = torch.as_tensor(normal) * 832
        xyxy = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), 1)
        torch.testing.assert_close(restore_boxes(xyxy, size, resized, pad), torch.as_tensor(boxes))

    def test_complete_effective_windows_include_tail(self):
        self.assertEqual(detection_windows(1058, 8), [2] * 66 + [1])
        self.assertEqual(detection_windows(1058, 16), [1] * 67)
        self.assertEqual(lr_factor(0, 0), 0.1)
        self.assertAlmostEqual(lr_factor(2, 1), 1)
        self.assertAlmostEqual(lr_factor(39, 1), 0.1)


if __name__ == "__main__":
    unittest.main()
