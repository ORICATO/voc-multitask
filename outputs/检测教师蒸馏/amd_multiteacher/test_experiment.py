import unittest

from experiment import balanced_workers, pick_fastest


class SchedulerTests(unittest.TestCase):
    def test_selects_fastest_valid_layout(self):
        samples = [{"lanes": 1, "wall": 35, "safe": True}, {"lanes": 2, "wall": 24, "safe": True},
                   {"lanes": 3, "wall": 18, "safe": False}]
        self.assertEqual(pick_fastest(samples)["lanes"], 2)

    def test_small_tie_prefers_fewer_lanes(self):
        self.assertEqual(pick_fastest([{"lanes": 1, "wall": 30, "safe": True},
                                       {"lanes": 2, "wall": 29.5, "safe": True}])["lanes"], 1)

    def test_worker_budget_for_two_and_six_jobs(self):
        self.assertEqual(balanced_workers(16, 2), 6)
        self.assertEqual(balanced_workers(16, 6), 1)
