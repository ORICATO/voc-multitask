import unittest

from run import DEV_ARMS, lock_selection, optimizer_batches


def metrics(mean, ap, tiny, parameters):
    return {"joint": {"mean": mean, "map50": ap, "targets": {"tiny_detect": [tiny, 50]}},
            "parameters": parameters}


class SelectionTest(unittest.TestCase):
    def test_epoch_comes_from_neck_truth_and_ties_choose_earliest(self):
        reports = {arm: {i: metrics(80., 70., 5, 10) for i in range(1, 7)} for arm in DEV_ARMS}
        reports["neck"][1] = metrics(100., 70., 5, 10)
        reports["neck"][3] = metrics(81., 70., 5, 10)
        reports["neck"][6] = metrics(81., 70., 5, 10)
        reports["neck_kd"][5] = metrics(99., 90., 5, 20)
        reports["neck_kd"][3] = metrics(82., 71., 6, 20)
        reports["head"][3] = metrics(82., 71., 6, 15)
        self.assertEqual(lock_selection(reports), {"epoch": 3, "winner": "head"})

    def test_partial_optimizer_batch_is_retained_and_never_duplicated(self):
        batches = list(optimizer_batches(list(range(1058)), physical=2))
        self.assertEqual(len(batches), 133)
        self.assertEqual(batches[0], [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(batches[-1], [[1056, 1057]])
        self.assertEqual([i for step in batches for micro in step for i in micro], list(range(1058)))

    def test_batch_eight_keeps_same_effective_group_boundaries(self):
        batches = list(optimizer_batches(list(range(18)), physical=8))
        self.assertEqual(batches, [[list(range(8))], [list(range(8, 16))], [[16, 17]]])


if __name__ == "__main__":
    unittest.main()
