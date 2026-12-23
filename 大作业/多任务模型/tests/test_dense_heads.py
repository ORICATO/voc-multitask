import math
import unittest

import torch

from voc_heads.classification import ClassificationHead
from voc_heads.geometry import ImageGeometry
from voc_heads.segmentation import SegmentationHead


class ClassificationTests(unittest.TestCase):
    def test_pooling_weights_partial_cells_in_each_image(self):
        head = ClassificationHead()
        with torch.no_grad():
            head.classifier.weight.zero_()
            head.classifier.weight[:, 0] = 1
            head.classifier.bias.zero_()
        # A 2x3 grid covers a 6x12 canvas. Valid rows have heights 1,3
        # and valid columns have widths 2,4,0 for the first image.
        values = torch.tensor([[2, 5, 800], [8, 11, 900]]).float()
        features = values.expand(2, 1024, 2, 3).clone().requires_grad_()
        geometry = [
            ImageGeometry((4, 6), (4, 6), (6, 12), (2, 2)),
            ImageGeometry((3, 4), (3, 4), (6, 12), (8, 3)),
        ]
        result = head(features, geometry)
        expected_means = torch.tensor([(2*2 + 5*4 + 8*6 + 11*12)/24, 900.])
        torch.testing.assert_close(result, expected_means[:, None].expand(2, 20))
        self.assertEqual(result.shape, (2, 20))
        result.sum().backward()
        self.assertEqual(features.grad[0, :, :, 2].count_nonzero().item(), 0)
        self.assertGreater(features.grad[0, :, 0, 0].abs().sum().item(), 0)

    def test_raw_voc_labels_and_independent_sigmoids(self):
        logits = torch.zeros(1, 20, dtype=torch.float16)
        logits[0, :3] = torch.tensor([2., 4., -300.])
        logits.requires_grad_()
        labels = torch.zeros_like(logits, dtype=torch.int8)
        labels[0, :2] = torch.tensor([1, -1])
        head = ClassificationHead()
        loss = head.loss(logits, labels)
        want = (math.log1p(math.exp(-2)) + math.log1p(math.exp(4))) / 2
        self.assertAlmostEqual(loss.item(), want, places=6)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertLess(logits.grad[0, 0], 0)
        self.assertGreater(logits.grad[0, 1], 0)
        self.assertEqual(logits.grad[0, 2:].count_nonzero().item(), 0)
        probs, detected = head.predict(logits)
        self.assertEqual(probs.shape, (1, 20))
        self.assertEqual(detected.dtype, torch.bool)
        self.assertEqual(detected[0, :4].tolist(), [True, True, False, True])
        self.assertAlmostEqual(probs[0, 0].item(), 1 / (1 + math.exp(-2)), places=6)
        self.assertEqual(head.predict(logits, threshold=0.95)[1].sum().item(), 1)

    def test_difficult_only_batch_has_zero_gradient(self):
        logits = torch.randn(2, 20, requires_grad=True)
        loss = ClassificationHead().loss(logits, torch.zeros_like(logits))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(logits.grad.count_nonzero().item(), 0)

    def test_invalid_raw_labels_raise_before_loss(self):
        logits = torch.zeros(1, 20)
        head = ClassificationHead()
        for value, dtype in ((float("nan"), torch.float32), (255, torch.uint8),
                             (-2, torch.int64), (0.25, torch.float32),
                             (False, torch.bool), (1 + 0j, torch.complex64)):
            with self.subTest(value=value, dtype=dtype):
                labels = torch.ones(1, 20, dtype=dtype)
                labels[0, 3] = value
                with self.assertRaises(ValueError):
                    head.loss(logits, labels)


class SegmentationTests(unittest.TestCase):
    def test_requires_full_class_index_mask(self):
        geom = ImageGeometry((2, 2), (2, 2), (2, 2), (0, 0))
        with self.assertRaises(ValueError):
            SegmentationHead().loss(torch.zeros(1, 21, 2, 2), torch.ones(1, 2, 2).bool(), [geom])

    def test_all_four_feature_scales_contribute_to_c2_predictions(self):
        features = [torch.randn(1, c, h, w, requires_grad=True) for c, h, w in
                    [(128, 9, 13), (256, 5, 7), (512, 3, 4), (1024, 2, 2)]]
        result = SegmentationHead()(features)
        self.assertEqual(result.shape, (1, 21, 9, 13))
        result.square().mean().backward()
        for feature in features:
            self.assertGreater(feature.grad.abs().sum().item(), 0)

    def test_loss_counts_valid_pixels_observes_void_and_excludes_padding(self):
        geometries = [
            ImageGeometry((1, 3), (1, 3), (2, 4), (1, 1)),
            ImageGeometry((1, 1), (1, 1), (2, 4), (0, 0)),
        ]
        scores = torch.zeros(2, 21, 2, 4)
        scores[0, 20, 1, 1] = math.log(20)
        scores.requires_grad_()
        masks = torch.zeros(2, 2, 4, dtype=torch.uint8)
        masks[0, 1, 1:] = torch.tensor([20, 255, 0], dtype=torch.uint8)
        masks[1, 0, 0] = 7
        loss = SegmentationHead().loss(scores, masks, geometries)
        self.assertAlmostEqual(loss.item(), (math.log(2) + 2 * math.log(21)) / 3, places=6)
        loss.backward()
        positions = scores.grad.abs().sum(1).ne(0)
        self.assertEqual(positions.nonzero().tolist(), [[0, 1, 1], [0, 1, 3], [1, 0, 0]])
        self.assertEqual(masks[0, 0, 0].item(), 0)

    def test_all_void_has_zero_loss_and_gradient_at_c2_resolution(self):
        scores = torch.randn(1, 21, 2, 3, requires_grad=True)
        masks = torch.full((1, 8, 12), 255, dtype=torch.uint8)
        geom = ImageGeometry((8, 12), (8, 12), (8, 12), (0, 0))
        loss = SegmentationHead().loss(scores, masks, [geom])
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(scores.grad.count_nonzero().item(), 0)

    def test_predict_crops_unflips_and_resizes_scores_before_argmax(self):
        scores = torch.zeros(2, 21, 3, 5)
        scores[:, 11] = 1  # Dominant only in padding.
        scores[:, 1, 1, 1] = 2
        scores[:, 20, 1, 2] = 10
        geometries = [
            ImageGeometry((1, 4), (1, 2), (3, 5), (1, 1)),
            ImageGeometry((2, 4), (1, 2), (3, 5), (1, 1), flipped=True),
        ]
        normal, flipped = SegmentationHead().predict(scores, geometries)
        self.assertEqual(normal.dtype, torch.uint8)
        self.assertEqual(normal.tolist(), [[1, 20, 20, 20]])
        self.assertEqual(flipped.tolist(), [[20, 20, 20, 1], [20, 20, 20, 1]])

    def test_predict_upsamples_to_canvas_before_removing_padding(self):
        scores = torch.zeros(1, 21, 1, 2)
        scores[0, 3, 0, 0] = 2
        scores[0, 7, 0, 1] = 2
        geom = ImageGeometry((1, 3), (1, 3), (1, 6), (2, 0))
        result, = SegmentationHead().predict(scores, [geom])
        self.assertEqual(result.tolist(), [[3, 7, 7]])


if __name__ == "__main__":
    unittest.main()
