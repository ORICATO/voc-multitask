import unittest

import torch

from voc_kd_inputs.voc_heads.detection import DetectionHead, LevelOutput
from voc_kd_inputs.voc_heads.geometry import ImageGeometry

from candidates import CandidateImage


class CandidateImageTest(unittest.TestCase):
    def test_base_predictions_match_stock_order_with_padding_and_topk_ties(self):
        torch.manual_seed(7)
        shapes = ((32, 32), (16, 16), (8, 8), (4, 4), (2, 2))
        outputs = []
        for height, width in shapes:
            logits = torch.randint(-5, 6, (2, 20, height, width)).half()
            distances = torch.rand(2, 4, height, width) * 55
            distances[0, :, height // 4, width // 3] = torch.nan
            distances[1, :, 5:8, 5:8] = 0
            centers = torch.randint(-3, 4, (2, 1, height, width)).half()
            outputs.append(LevelOutput(logits, distances, centers))
        geometry = [
            ImageGeometry.letterbox((333, 183), (256, 256), flipped=True),
            ImageGeometry.letterbox((111, 323), (256, 256)),
        ]
        stock = DetectionHead().predict(outputs, geometry)
        for image, expected in enumerate(stock):
            cached = CandidateImage(outputs, image, geometry[image])
            predicted, trace = cached.run()
            self.assertEqual(trace, [])
            for name in expected:
                self.assertTrue(torch.equal(predicted[name], expected[name]), name)
            truth = {"boxes": torch.tensor([[10, 10, 20, 20]]), "labels": torch.tensor([1])}
            predicted, trace = cached.run(truth=truth)
            for name in expected:
                self.assertTrue(torch.equal(predicted[name], expected[name]), name)
            ious = [trace[0][name] for name in ("raw_iou", "score_iou", "topk_iou",
                                                 "nms_iou", "cap_iou")]
            self.assertEqual(ious, sorted(ious, reverse=True))

    def test_p2_trace_is_class_aware_after_raw_and_reports_nms(self):
        logits = torch.full((1, 20, 1, 2), -15.)
        logits[0, 0, 0] = torch.tensor([3., 2.])
        logits[0, 1, 0, 1] = 4.
        distances = torch.tensor([[[[2., 4.]], [[2., 2.]], [[8., 4.]], [[4., 4.]]]])
        centers = torch.full((1, 1, 1, 2), 8.)
        geo = ImageGeometry((8, 16), (8, 16), (8, 16), (0, 0))
        candidates = CandidateImage([LevelOutput(logits, distances, centers)], 0, geo, (4,))
        truth = {"boxes": torch.tensor([[2., 0., 10., 6.], [2., 0., 10., 6.]]),
                 "labels": torch.tensor([1, 3])}
        detections, trace = candidates.run(truth=truth)
        self.assertEqual(detections["labels"].tolist(), [2, 1])
        self.assertEqual(detections["boxes"].tolist(),
                         [[2., 0., 10., 6.], [0., 0., 10., 6.]])
        self.assertEqual(trace[0]["raw_iou"], 1.)
        self.assertEqual(trace[0]["score_iou"], 1.)
        self.assertEqual(trace[0]["topk_iou"], 1.)
        self.assertAlmostEqual(trace[0]["nms_iou"], .8)
        self.assertAlmostEqual(trace[0]["cap_iou"], .8)
        self.assertEqual(trace[1]["raw_iou"], 1.)
        self.assertEqual(trace[1]["score_iou"], 0.)
        _, trace = candidates.run(topk=2, truth=truth)
        self.assertEqual(trace[0]["score_iou"], 1.)
        self.assertAlmostEqual(trace[0]["topk_iou"], .8)
        _, trace = candidates.run(score=.95, truth=truth)
        self.assertAlmostEqual(trace[0]["score_iou"], .8)

    def test_trace_distinguishes_nms_from_global_cap(self):
        logits = torch.full((1, 20, 1, 101), -15.)
        logits[0, 0, 0] = 3.
        logits[0, 0, 0, 100] = 2.
        distances = torch.full((1, 4, 1, 101), 1.)
        centers = torch.full((1, 1, 1, 101), 8.)
        geo = ImageGeometry((4, 404), (4, 404), (4, 404), (0, 0))
        candidates = CandidateImage([LevelOutput(logits, distances, centers)], 0, geo, (4,))
        truth = {"boxes": torch.tensor([[401., 1., 403., 3.]]), "labels": torch.tensor([1])}
        detections, trace = candidates.run(truth=truth)
        self.assertEqual(len(detections["labels"]), 100)
        self.assertEqual(trace[0]["nms_iou"], 1.)
        self.assertEqual(trace[0]["cap_iou"], 0.)
        self.assertEqual(candidates.run(score=1.)[0]["boxes"].shape, (0, 4))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
