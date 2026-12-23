import unittest

import torch

from voc_heads.assignment import DEFAULT_BOUNDARIES, STRIDES, assign_points, make_points, valid_points
from voc_heads.geometry import ImageGeometry


class AssignmentTest(unittest.TestCase):
    def test_pyramid_grid_uses_row_major_xy_order(self):
        points, strides = make_points([(2, 3), (1, 2), (1, 1), (1, 1), (1, 1)], "cpu")
        expected = [[4, 4], [12, 4], [20, 4], [4, 12], [12, 12], [20, 12],
                    [8, 8], [24, 8], [16, 16], [32, 32], [64, 64]]
        torch.testing.assert_close(points, torch.tensor(expected, dtype=torch.float32))
        self.assertEqual(strides.tolist(), [8] * 6 + [16] * 2 + [32, 64, 128])

    def test_content_bounds_and_padding(self):
        geo = ImageGeometry((8, 6), (8, 6), (16, 16), (5, 4))
        points = torch.tensor([[5, 4], [10, 11], [11, 6], [7, 12], [4, 5], [6, 3]],
                              dtype=torch.float32)
        valid = valid_points(points, geo)
        self.assertEqual(valid.tolist(), [True, True, False, False, False, False])
        indices, distances = assign_points(points, torch.full((6,), 8), valid,
                                           torch.tensor([[0., 0., 16., 16.]]), torch.tensor([1]))
        self.assertEqual(indices.tolist(), [0, 0, -2, -2, -2, -2])
        torch.testing.assert_close(distances[0], torch.tensor([5., 4., 11., 12.]))
        self.assertTrue((distances[~valid] == 0).all())

    def test_strict_box_and_center_edges(self):
        points = torch.tensor([[5, 8], [6, 8], [20, 8], [8, 8], [9, 8], [32, 8], [31, 8]],
                              dtype=torch.float32)
        valid = torch.ones(len(points), dtype=torch.bool)
        strides = torch.full((len(points),), 8)
        labels = torch.tensor([1])
        # A narrow box makes the actual box edge the limiting condition.
        index, _ = assign_points(points[:2], strides[:2], valid[:2],
                                 torch.tensor([[5., 0., 15., 16.]]), labels)
        self.assertEqual(index.tolist(), [-1, 0])
        # The center square for x=20 spans (8,32), strictly excluding both edges.
        index, _ = assign_points(points[2:], strides[2:], valid[2:],
                                 torch.tensor([[0., 0., 40., 16.]]), labels)
        self.assertEqual(index.tolist(), [0, -1, 0, -1, 0])

    def test_regression_ranges_include_only_the_upper_endpoint(self):
        for i, boundary in enumerate(DEFAULT_BOUNDARIES):
            points = torch.tensor([[400., 400.], [400., 400.]])
            strides = torch.tensor(STRIDES[i:i+2])
            valid = torch.ones(2, dtype=torch.bool)
            for distance, expected in ((boundary, [0, -1]), (boundary + 0.125, [-1, 0])):
                with self.subTest(boundary=boundary, distance=distance):
                    box = torch.tensor([[400-distance, 399, 400+distance, 401]], dtype=torch.float32)
                    index, _ = assign_points(points, strides, valid, box, torch.tensor([1]))
                    self.assertEqual(index.tolist(), expected)

    def test_smaller_area_then_xml_order_resolves_overlaps(self):
        points = torch.tensor([[10., 10.], [110., 110.]])
        boxes = torch.tensor([[0., 0., 21., 21.], [4., 5., 18., 15.], [3., 6., 17., 16.]])
        index, distances = assign_points(points, torch.tensor([8, 8]),
                                         torch.tensor([True, True]), boxes, torch.tensor([2, 20, 1]))
        self.assertEqual(index.tolist(), [1, -1])
        self.assertEqual(distances.tolist(), [[6, 5, 8, 5], [0, 0, 0, 0]])

    def test_equal_voc_areas_keep_xml_order_after_resize(self):
        # Two sheep in 2009_001768 have the same inclusive 127 × 343 VOC extent.
        geo = ImageGeometry.letterbox((418, 500))
        boxes = geo.voc_boxes_to_canvas(torch.tensor([[71, 42, 197, 384], [155, 31, 281, 373]]))
        points = torch.tensor([[176., 240.], [176., 272.]])
        indices, distances = assign_points(points, torch.tensor([32, 32]), valid_points(points, geo),
                                            boxes, torch.tensor([17, 17]))
        self.assertEqual(indices.tolist(), [0, 0])
        expected = torch.cat((points - boxes[0, :2], boxes[0, 2:] - points), dim=1)
        torch.testing.assert_close(distances, expected)

    def test_empty_boxes_and_empty_locations(self):
        points = torch.zeros((2, 2))
        index, distances = assign_points(points, torch.tensor([8, 8]), torch.tensor([True, False]),
                                         torch.empty((0, 4)), torch.empty(0, dtype=torch.long))
        self.assertEqual(index.tolist(), [-1, -2])
        self.assertTrue((distances == 0).all())
        index, distances = assign_points(points[:0], torch.empty(0), torch.empty(0, dtype=torch.bool),
                                         torch.tensor([[0., 0., 10., 10.]]), torch.tensor([1]))
        self.assertEqual(tuple(index.shape), (0,))
        self.assertEqual(tuple(distances.shape), (0, 4))


if __name__ == "__main__":
    unittest.main()
