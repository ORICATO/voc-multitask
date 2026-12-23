import unittest

import numpy as np
import torch
import torch.nn.functional as F

from projection import IMAGE_GROUPS, SEG_GROUPS, VOC, map_ade_mask, project_imagenet, restore_segmentation


class ProjectionTest(unittest.TestCase):
    def test_projected_probability_sums_subclasses_and_retains_unmapped_mass(self):
        x = torch.zeros(1, 1000)
        x[0, 404], x[0, 895], x[0, 0] = .26, .26, .48
        result = project_imagenet(x)
        self.assertAlmostEqual(float(result[0, VOC.index("aeroplane")]), .52, places=6)
        self.assertAlmostEqual(float(result.sum()), .52, places=6)
        self.assertEqual(float(result[0, VOC.index("pottedplant")]), 0.0)
        self.assertEqual(sum(bool(v) for v in result[0] >= .50), 1)

    def test_ADE_argmax_precedes_projection_and_unknown_uses_background(self):
        logits = torch.full((150, 1, 2), -10., dtype=torch.float32)
        logits[90, 0] = torch.tensor([2., .1])
        logits[126, 0] = torch.tensor([0., 4.])
        ade, voc = restore_segmentation(logits, (1, 5))
        expected = F.interpolate(logits[None], size=(1, 5), mode="bilinear",
                                 align_corners=False)[0].argmax(0)
        torch.testing.assert_close(ade.long(), expected)
        self.assertEqual(voc.shape, (1, 5))
        self.assertEqual(int(voc[0, 0]), 1)
        self.assertEqual(int(voc[0, -1]), 0)
        self.assertTrue(np.array_equal(map_ade_mask(ade.numpy()), voc.numpy()))

    def test_mapping_contains_disjoint_indices_and_expected_coverage(self):
        self.assertEqual(sum(bool(x) for x in IMAGE_GROUPS), 19)
        self.assertEqual(sum(bool(x) for x in SEG_GROUPS), 13)
        for groups, limit in ((IMAGE_GROUPS, 1000), (SEG_GROUPS, 150)):
            flat = [i for group in groups for i in group]
            self.assertEqual(len(flat), len(set(flat)))
            self.assertTrue(all(0 <= i < limit for i in flat))


if __name__ == "__main__":
    unittest.main()
