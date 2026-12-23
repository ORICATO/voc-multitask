import unittest

import numpy as np
import torch

from train_teacher import course_score, group_indices, normalize_batch, restore_mask, split_roster


class TeacherTrainingTests(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self):
        train, val = split_roster([str(i) for i in range(1573)])
        self.assertEqual((len(train), len(val)), (1258, 315))
        self.assertFalse(set(train) & set(val))
        self.assertEqual((train, val), split_roster([str(i) for i in reversed(range(1573))]))
        with self.assertRaises(ValueError):
            split_roster(["duplicate"] * 1573)

    def test_accumulation_keeps_tail_and_all_ids(self):
        groups = list(group_indices(np.arange(1258), 16, 4))
        self.assertEqual(len(groups), 79)
        self.assertEqual([len(x) for x in groups[-1]], [4, 4, 2])
        np.testing.assert_array_equal(np.concatenate([x for group in groups for x in group]), np.arange(1258))

    def test_flip_keeps_image_mask_registration_and_ignore(self):
        pixels = np.array([[[[0, 0, 0], [255, 255, 255]]]], dtype=np.uint8)
        masks = np.array([[[255, 1]]], dtype=np.uint8)
        image, mask = normalize_batch(pixels, masks, np.array([True]), "cpu", "segmentation")
        self.assertGreater(float(image[0, 0, 0, 0]), float(image[0, 0, 0, 1]))
        self.assertEqual(mask.tolist(), [[[1, 255]]])

    def test_restore_returns_voc_ids_at_original_size(self):
        logits = torch.zeros(21, 2, 2)
        logits[17] = 4
        result = restore_mask(logits, (7, 11))
        self.assertEqual(tuple(result.shape), (7, 11))
        self.assertEqual(result.dtype, torch.uint8)
        self.assertTrue(result.eq(17).all())

    def test_segmentation_score_is_scalar_and_ignores_void(self):
        prediction = [np.asarray([[0, 1, 0, 4]], dtype=np.uint8)]
        truth = [np.asarray([[0, 1, 1, 255]], dtype=np.uint8)]
        score = course_score("segmentation", prediction, truth)
        self.assertIsInstance(score, float)
        self.assertEqual(score, .5)


if __name__ == "__main__":
    unittest.main()
