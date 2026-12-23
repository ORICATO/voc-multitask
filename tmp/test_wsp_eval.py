from pathlib import Path
import importlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs/联合推理_骨干权重编辑"))


class ScoreAndPatchTest(unittest.TestCase):
    def test_matching_and_backbone_edit(self):
        self.assertIsNotNone(importlib.util.find_spec("run_wsp"), "missing experiment runner")
        from run_wsp import checked_weights, matched
        boxes = np.array([[0, 0, 5, 5], [0, 0, 5, 5]])
        gt = {"boxes": boxes[:1], "labels": np.array([1])}
        det = {"boxes": boxes, "labels": np.array([1, 1]), "scores": np.array([.49,.48])}
        self.assertEqual(matched(det, gt, .5), set())
        self.assertEqual(matched(det, gt, 0), {0})
        source = {"backbone.w": torch.ones(2), "heads.w": torch.ones(2)}
        with self.assertRaises(ValueError):
            checked_weights(source, {"heads.w": torch.ones(2)})
        updated, _ = checked_weights(source, {"backbone.w": torch.tensor([.5,0.])})
        self.assertEqual(updated["backbone.w"].tolist(), [1.5,1.])
        self.assertEqual(source["backbone.w"].tolist(), [1.,1.])
        self.assertTrue(torch.equal(updated["heads.w"], source["heads.w"]))


if __name__ == "__main__":
    unittest.main()
