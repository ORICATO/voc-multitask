import unittest

import numpy as np

from calibrate import fit, metrics, split_folds, robust


class ThresholdTests(unittest.TestCase):
    def test_stratification_spreads_cooccurring_classes_across_real_validation_folds(self):
        from calibrate import ROOT
        with np.load(ROOT/"validation_inputs.npz") as data:
            y=data["truth"]
        f=split_folds(y,5,42)
        support=np.stack([(y[f==i]==1).sum(axis=0) for i in range(5)])
        self.assertLessEqual(int(np.ptp(support,axis=0).max()),1)

    def test_difficult_tags_and_threshold_equality(self):
        labels = np.array([[1], [1], [-1], [0]])
        scores = np.array([[.55], [.425], [.40], [.90]])
        self.assertAlmostEqual(fit(scores, labels, 0., 0)[0], .425)
        m = metrics(scores >= .55, labels)
        self.assertEqual((m["TP"][0], m["FP"][0], m["FN"][0]), (1, 0, 1))
        self.assertAlmostEqual(m["F1"][0], 2/3)
        self.assertAlmostEqual(fit(scores, labels, .1, 4)[0], .55)

    def test_tied_f1_prefers_incumbent(self):
        p = np.array([[.9], [.1], [.32]])
        self.assertEqual(fit(p, np.array([[1],[-1],[0]]), 0., 0)[0], .55)

    def test_deterministic_equal_folds_disjoint_and_no_lost_samples(self):
        y = np.full((315,20),-1)
        y[::3,0] = 1
        y[1::9,1] = 1
        f = split_folds(y,5,42)
        np.testing.assert_array_equal(f,split_folds(y,5,42))
        np.testing.assert_array_equal(np.bincount(f),np.full(5,63))
        self.assertLessEqual(np.ptp(np.bincount(f[y[:,1]==1],minlength=5)),1)

    def test_no_oof_improvement_reverts_to_reference(self):
        y = np.tile([[1], [-1]], (15, 1))
        p = np.where(y>0, .8, .2)
        out = robust(p, y)
        self.assertEqual(out["thresholds"].tolist(), [.55])
        np.testing.assert_array_equal(out["oof"], y>0)


if __name__ == "__main__":
    unittest.main()
