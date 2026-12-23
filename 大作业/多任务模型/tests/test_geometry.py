import unittest

import torch

from voc_heads.geometry import ImageGeometry, VOC_CLASSES


class GeometryTests(unittest.TestCase):
    def test_exact_canvas_edges_with_fractional_resize_ratio(self):
        geometry = ImageGeometry.letterbox((282, 282))
        canvas = geometry.voc_boxes_to_canvas(torch.tensor([[1, 1, 282, 282]]))
        torch.testing.assert_close(canvas, torch.tensor([[0., 0., 512., 512.]]), rtol=0, atol=0)

    def test_partial_padding_flipped_box_round_trip(self):
        geometry = ImageGeometry.letterbox((375, 500), flipped=True)
        self.assertEqual(geometry.resized_size, (384, 512))
        self.assertEqual(geometry.pad_xy, (0, 64))
        voc = torch.tensor([[1, 1, 500, 375], [401, 26, 500, 80], [14, 14, 14, 14]])
        canvas = geometry.voc_boxes_to_canvas(voc)
        torch.testing.assert_close(canvas[0], torch.tensor([0., 64., 512., 448.]))
        torch.testing.assert_close(canvas[1, 0], torch.tensor(0.))
        torch.testing.assert_close(geometry.boxes_to_original(canvas),
                                   voc.float() - torch.tensor([1., 1., 0., 0.]),
                                   atol=4e-5, rtol=1e-5)
        self.assertEqual(VOC_CLASSES[14], "person")

    def test_clips_before_inverse_and_supports_empty_boxes(self):
        geometry = ImageGeometry((11, 25), (22, 50), (64, 64), (7, 21))
        actual = geometry.boxes_to_original(torch.tensor([[-2., 0., 90., 70.]]))
        torch.testing.assert_close(actual, torch.tensor([[0., 0., 25., 11.]]))
        self.assertEqual(tuple(geometry.boxes_to_original(torch.empty(0, 4)).shape), (0, 4))
        with self.assertRaises(ValueError):
            ImageGeometry((11, 25), (22, 50), (64, 64), (25, 21))


if __name__ == "__main__":
    unittest.main()

