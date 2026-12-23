import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import run_combo3 as runner


class RuntimePolicyTests(unittest.TestCase):
    def test_selected_policy_reaches_decode_and_applies_joint_score(self):
        item = {"class_present": torch.tensor([True]), "boxes": torch.zeros((1, 4)),
                "labels": torch.tensor([1]), "scores": torch.tensor([.8]),
                "mask": torch.zeros((1, 1), dtype=torch.uint8)}
        heads = SimpleNamespace(predict=Mock(return_value=[item]))
        model = SimpleNamespace(heads=heads)
        with (
            patch.object(runner, "prepare", return_value=SimpleNamespace(support=torch.tensor([0.]))),
            patch.object(runner, "apply_cls", return_value=item["class_present"]),
            patch.object(runner, "apply_seg", return_value=item["mask"]),
        ):
            output = runner.decode_predictions(model, {"segmentation": [torch.zeros(1)]}, [None],
                                              nms_iou=runner.DEFAULT_NMS_IOU,
                                              box_mask_alpha=runner.DEFAULT_BOX_MASK_ALPHA)
        self.assertEqual(heads.predict.call_args.kwargs["nms_iou"], .50)
        np.testing.assert_allclose(output["native"][0]["scores"], [.8])
        np.testing.assert_allclose(output["joint"][0]["scores"], [.4])

    def test_numbers_are_bounded(self):
        self.assertEqual(runner.unit_interval("0.50"), .50)
        for value in ("-0.01", "1.01", "nan"):
            with self.assertRaises(ValueError):
                runner.unit_interval(value)


if __name__ == "__main__":
    unittest.main()
