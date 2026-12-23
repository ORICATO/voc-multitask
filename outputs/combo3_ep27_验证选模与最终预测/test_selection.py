import unittest

from select_validation import choose


def example(name, f1, det, seg, **kw):
    row = dict(recipe=name, group="all", mode="joint", images=315,
               macro_f1=f1, mAP50=det, mIoU=seg, mean=(f1 + det + seg) / 3)
    row.update(kw)
    return row


class SelectionTests(unittest.TestCase):
    def test_selects_distinct_validation_strengths(self):
        rows = [example("hard050", .1, .1, .1), example("shared_512", .5, .5, .5),
                example("a", .80, .90, .85), example("b", .90, .7, .7),
                example("c", .7, .7, .90), example("other", .51, .51, .51)]
        picks = choose(rows)
        self.assertEqual(list(picks), ["a", "c", "b", "shared_512"])

    def test_no_test_or_development_metric_can_select_a_model(self):
        rows = [example("hard050", .1, .1, .1), example("shared_512", .5, .5, .5),
                example("a", .8, .8, .8), example("b", 1., 1., 1., images=700),
                example("c", 1., 1., 1., group="dev", images=157)]
        self.assertEqual(list(choose(rows)), ["a", "shared_512"])

    def test_mismatch_and_duplicates_rejected(self):
        rows = [example("hard050", .1, .1, .1), example("shared_512", .5, .5, .5)]
        for invalid in [example("a", .7, .7, .7, mean=.9), rows[1]]:
            with self.assertRaises(ValueError):
                choose(rows+[invalid])


if __name__ == "__main__":
    unittest.main()
