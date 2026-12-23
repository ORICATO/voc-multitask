import unittest

import numpy as np

from evaluate_full import TRACE_KEYS, effects, resampling_weights


class DifferenceTests(unittest.TestCase):
    def test_native_joint_and_interaction_keep_direction(self):
        examples = np.array([10.0, 13.0, 12.0, 16.0])
        result = effects(*examples)
        self.assertEqual(tuple(result), TRACE_KEYS)
        self.assertEqual(tuple(result.values()), (2.0, 3.0, 3.0, 4.0, 1.0))

    def test_effects_accept_vectorized_replicates_and_all_task_metrics(self):
        raw_gt = np.zeros((2, 4))
        joint_gt = np.full((2, 4), 2.0)
        raw_kd = np.full((2, 4), 1.0)
        joint_kd = np.array([[4, 3, 5, 6], [1, 0, 2, 3]], dtype=float)
        result = effects(raw_gt, joint_gt, raw_kd, joint_kd)
        np.testing.assert_array_equal(result["interaction"], [[1, 0, 2, 3], [-2, -3, -1, 0]])
        np.testing.assert_array_equal(result["kd_joint"] - result["kd_native"], result["interaction"])
        np.testing.assert_array_equal(result["joint_kd"] - result["joint_gt"], result["interaction"])

    def test_resampling_draws_are_reproducible_across_chunk_sizes(self):
        a = np.concatenate(list(resampling_weights(13, 135, chunk_size=64)))
        b = np.concatenate(list(resampling_weights(13, 135, chunk_size=25)))
        self.assertEqual(a.shape, (135, 13))
        np.testing.assert_array_equal(a.sum(axis=1), 13)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
