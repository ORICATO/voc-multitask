import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from voc_heads.geometry import ImageGeometry

from feature_cache import (
    CHANNELS,
    aligned_grid,
    load_points,
    native_points,
    sample_teacher,
    save_shard,
)


class FeatureCacheTest(unittest.TestCase):
    def test_square_grids_use_cell_centers_and_bilinear_interpolation(self):
        student = ImageGeometry.letterbox((512, 512), (512, 512))
        teacher = ImageGeometry.letterbox((512, 512), (832, 832))
        points = torch.tensor([[100.0, 164.0], [300.0, 404.0]])
        grid, keep = aligned_grid(points, student, teacher, 8)
        torch.testing.assert_close(grid, 2 * points / 512 - 1)
        self.assertEqual(keep.tolist(), [True, True])
        axis = (torch.arange(104, dtype=torch.float32) + 0.5) * 8
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        features = torch.stack([xx, yy])
        torch.testing.assert_close(sample_teacher(features, grid), points * (832 / 512))

    def test_rounding_padding_and_flip_are_mapped_before_resampling(self):
        original_size = (319, 499)
        student = ImageGeometry.letterbox(original_size, (512, 512))
        teacher = ImageGeometry.letterbox(original_size, (832, 832), flipped=True)
        self.assertEqual(student.resized_size, (327, 512))
        self.assertEqual(teacher.resized_size, (532, 832))
        self.assertEqual(student.pad_xy, (0, 92))
        in_content = torch.tensor([[84.0, 200.0]])
        grid, keep = aligned_grid(in_content, student, teacher, 8)
        expected = torch.tensor([[832 - 84 * 832 / 512, 150 + 108 * 532 / 327]])
        torch.testing.assert_close(grid, 2 * expected / 832 - 1)
        self.assertEqual(keep.tolist(), [True])
        both_flipped = ImageGeometry.letterbox(original_size, (512, 512), flipped=True)
        same_view_grid, _ = aligned_grid(torch.tensor([[428.0, 200.0]]), both_flipped, teacher, 8)
        torch.testing.assert_close(same_view_grid, grid)
        _, outside_keep = aligned_grid(torch.tensor([[80.0, 88.0], [80.0, 92.5]]), student, teacher, 8)
        self.assertEqual(outside_keep.tolist(), [False, False])

    def test_empty_and_unmatched_targets_keep_shaped_empty_sparse_levels(self):
        size = (512, 512)
        student = ImageGeometry.letterbox(size)
        boxes = torch.tensor([[11.0, 12.0, 39.0, 40.0], [121.0, 122.0, 150.0, 152.0]])
        labels = torch.tensor([1, 2])
        result = native_points(student, boxes, labels, {1: 0})
        self.assertGreater(len(result[0][0]), 0)
        self.assertEqual(set(result[0][1].tolist()), {1})
        for size in (0, 2):
            empty = native_points(student, boxes[:size], labels[:size], {})
            for flat, gt, coords in empty.values():
                self.assertEqual((flat.shape, gt.shape, coords.shape), ((0,), (0,), (0, 2)))
        self.assertEqual(sample_teacher(torch.zeros(2, 104, 104), torch.empty(0, 2)).shape, (0, 2))

    def test_atomic_shard_round_trip_keeps_views_separate(self):
        empty = {
            i: (np.empty(0, np.int32), np.empty(0, np.int32), np.empty((0, CHANNELS[i]), np.float16))
            for i in range(2)
        }
        original = {**empty, 0: (np.array([3], np.int32), np.array([4], np.int32),
                                 np.ones((1, CHANNELS[0]), np.float16))}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_shard(root, "2010_000001", (original, empty), {"image_id": "2010_000001"})
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["2010_000001.npz"])
            got = load_points(root, "2010_000001", False)
            for actual, expected in zip(got[0], original[0], strict=True):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(load_points(root, "2010_000001", True)[1][2].shape, (0, CHANNELS[1]))


if __name__ == "__main__":
    unittest.main()
