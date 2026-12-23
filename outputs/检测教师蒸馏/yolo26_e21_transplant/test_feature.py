import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox


class FixtureTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(*[
            nn.AvgPool2d(2) if i in (0, 1, 3, 5, 7) else nn.BatchNorm2d(3)
            for i in range(11)
        ], nn.Linear(1, 1))  # Running the neck would raise a shape error.
        self.eval().requires_grad_(False)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        x = np.arange(263, dtype=np.uint16)
        bgr = np.broadcast_to(np.stack((x % 60, x % 160, x % 237), -1),
                              (512, 263, 3)).astype(np.uint8)
        self.path = Path(self.temp.name) / "photo.jpg"
        self.path.write_bytes(cv2.imencode(".jpg", bgr)[1].tobytes())
        self.im = cv2.imdecode(np.frombuffer(self.path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.teacher = FixtureTeacher()

    def sample(self, flipped=False, left=124):
        geometry = SimpleNamespace(original_size=(512, 263), pad_xy=(left, 0), resized_size=(512, 263),
                                   canvas_size=(512, 512), flipped=flipped)
        return dict(image_id="photo", original_size=(512, 263), geometry=geometry, image_path=self.path)

    def references(self, flipped):
        bgr = cv2.flip(self.im, 1) if flipped else self.im
        image = LetterBox((512, 512), auto=False)(image=bgr)
        x = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
        taps = []
        with torch.no_grad():
            for i, module in enumerate(self.teacher.model[:11]):
                x = module(x)
                if i in (4, 6, 10):
                    taps.append(x)
        return taps

    def test_flip_id_raster_and_fractional_alignment(self):
        from feature import feature_loss
        expected = [[], [], []]
        # A four-pixel change in the student's pad makes each bilinear target fractional.
        for flipped in (False, True):
            for level, (s, t) in enumerate(zip((8, 16, 32), self.references(flipped))):
                delta = 4 / s
                v = t * (1 - delta) + torch.roll(t, 1, -1) * delta
                centers = torch.arange(v.shape[-1]) * s + s / 2
                valid_t = centers[(124 <= centers) & (centers < 387)]
                valid = (128 <= centers) & (centers < 391) & (valid_t[0] <= centers-4) & (centers-4 <= valid_t[-1])
                v[..., ~valid] = 100
                expected[level].append(v)
        adapted = [torch.cat(a).requires_grad_() for a in expected]
        loss = feature_loss(self.teacher, [self.sample(False, 128), self.sample(True, 128)], adapted)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertLess(float(loss), 1e-10)

    def test_each_level_has_equal_weight_and_grad_only_on_valid_student_cells(self):
        from feature import feature_loss
        adapted, valid_masks, terms = [], [], []
        baseline = {k: v.clone() for k, v in self.teacher.state_dict().items()}
        for s, t, shift in zip((8, 16, 32), self.references(False), (.1, .2, .4)):
            centers = torch.arange(t.shape[-1]) * s + s / 2
            valid = (centers >= 124) & (centers < 387)
            rms = t[..., valid].square().mean().sqrt().clamp_min(.1)
            adapted.append((t + shift*rms).requires_grad_())
            valid_masks.append(valid)
            terms.append(.5 * shift**2)
        loss = feature_loss(self.teacher, [self.sample()], adapted)
        self.assertAlmostEqual(float(loss), sum(terms)/3, places=6)
        loss.backward()
        for a, valid in zip(adapted, valid_masks):
            self.assertTrue((a.grad[..., valid] > 0).all())
            self.assertEqual(a.grad[..., ~valid].count_nonzero().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        self.assertTrue(all(torch.equal(v, baseline[k]) for k,v in self.teacher.state_dict().items()))

    def test_quiet_teacher_uses_rms_floor(self):
        from feature import feature_loss
        for layer in self.teacher.model:
            if isinstance(layer, nn.BatchNorm2d):
                layer.weight.zero_()
        adapted = [torch.full((1, 3, n, n), .05, requires_grad=True) for n in (64, 32, 16)]
        loss = feature_loss(self.teacher, [self.sample()], adapted)
        self.assertAlmostEqual(float(loss), .125, places=6)


if __name__ == "__main__":
    unittest.main()
