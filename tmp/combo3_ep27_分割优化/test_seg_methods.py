import unittest

import numpy as np
import torch
from PIL import Image

from seg_methods import crop_window, local_mask_gate, lovasz_softmax, prepare_seg_view


class RegionLossTests(unittest.TestCase):
    def test_equal_perfectly_ranked_errors(self):
        probs = torch.tensor([[[[.75, .25]], [[.25, .75]]]], dtype=torch.float32)
        logits = probs.log().requires_grad_()
        truth = torch.tensor([[[0, 1]]])
        loss = lovasz_softmax(logits, truth)
        torch.testing.assert_close(loss, torch.tensor(.25))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_ignored_pixels_have_zero_gradient(self):
        logits = torch.tensor([[[[1., -8.]], [[-1., 8.]]]], requires_grad=True)
        target = torch.tensor([[[0, 255]]])
        val = lovasz_softmax(logits, target)
        torch.testing.assert_close(val, lovasz_softmax(logits[..., :1], target[..., :1]))
        val.backward()
        self.assertTrue(logits.grad[..., 1].eq(0).all())
        self.assertEqual(float(lovasz_softmax(logits, torch.full_like(target, 255))), 0.)


class ForegroundCropTests(unittest.TestCase):
    def test_crop_retains_candidate_inside_image_and_context(self):
        mask = np.zeros((80, 120), dtype=np.uint8)
        mask[0:9, 112:120] = 9
        x0, y0, x1, y1 = crop_window(mask)
        self.assertLess(x0, 112)
        self.assertEqual(y0, 0)
        self.assertEqual(x1, 120)
        self.assertGreater(y1, 9)

    def test_letterbox_masks_match_rgb_and_preserve_ignore_on_flip(self):
        array = np.zeros((30, 60), dtype=np.uint8)
        array[:, :8] = 9
        rgb = Image.fromarray(np.repeat((array > 0)[:, :, None], 3, axis=2).astype("uint8") * 255)
        mask = Image.fromarray(array)
        image, target, geo = prepare_seg_view(rgb, mask, flipped=True, size=32)
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertTrue(target[:geo.pad_xy[1]].eq(255).all())
        self.assertGreater(int((target[:, -5:] == 9).sum()), int((target[:, :5] == 9).sum()))
        self.assertTrue(set(target.unique().tolist()) <= {0, 9, 255})


class LocalRuleTests(unittest.TestCase):
    def test_requires_background_small_margin_and_spatial_support(self):
        logits = torch.full((21, 1, 4), -2.)
        logits[0] = 0.
        logits[9, 0] = torch.tensor([-.12, -.12, -.30, -.12])
        logits[18, 0, 3] = .05
        penalties = torch.full((20,), .25)
        support = torch.zeros_like(logits)
        support[9, 0] = torch.tensor([.60, .0, .60, .60])
        raw_mask = torch.zeros((1, 4), dtype=torch.uint8)
        result = local_mask_gate(logits, raw_mask, penalties, support, radius=1)
        self.assertEqual(result.tolist(), [[9, 0, 0, 18]])


if __name__ == "__main__":
    unittest.main()
