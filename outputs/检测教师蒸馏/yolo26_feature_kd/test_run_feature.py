import unittest

from run_feature import allocate


class ScheduleTests(unittest.TestCase):
    def test_prefers_both_six_epoch_pairs(self):
        self.assertEqual(allocate(2, 7200), (6, ["A0", "E21"]))

    def test_shortens_both_pairs_before_dropping_e21(self):
        self.assertEqual(allocate(2, 5200), (4, ["A0", "E21"]))
        self.assertEqual(allocate(2, 3600), (4, ["A0"]))

    def test_preserves_report_time(self):
        self.assertEqual(allocate(2, 2300), (0, []))
