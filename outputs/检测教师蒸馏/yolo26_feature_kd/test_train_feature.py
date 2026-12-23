import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from voc_heads.geometry import ImageGeometry

import train_feature as fit


def points(indices, gt, targets):
    return (np.asarray(indices, dtype=np.int64), np.asarray(gt, dtype=np.int64),
            np.asarray(targets, dtype=np.float16))


class FeatureLossTest(unittest.TestCase):
    def test_equal_image_and_box_weights_across_levels(self):
        # Across both levels: box 0 has three distances of 2; box 1 has one
        # distance of 0. The second image has no valid matches and counts as 0.
        p3 = torch.tensor([[[[1., 1., 1.]], [[0., 0., 0.]]]]).repeat(2, 1, 1, 1)
        p4 = torch.tensor([[[[1.]], [[0.]]]]).repeat(2, 1, 1, 1)
        p3.requires_grad_()
        p4.requires_grad_()
        matches = [
            {0: points([0, 1, 2], [0, 0, 1], [[0, 1], [0, 1], [1, 0]]),
             1: points([0], [0], [[0, 1]])},
            {},
        ]
        loss, counts = fit.feature_loss((p3, p4), (nn.Identity(), nn.Identity()), matches)
        self.assertAlmostEqual(loss.item(), 0.5)
        self.assertEqual(counts, {"images": 1, "gt": 2, "p3_points": 3, "p4_points": 1})
        loss.backward()
        self.assertGreater(torch.count_nonzero(p3.grad[0]).item(), 0)
        self.assertGreater(torch.count_nonzero(p4.grad[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(p3.grad[1]).item(), 0)

    def test_no_matches_leave_a_zero_gradient(self):
        p3 = torch.rand(1, 1, 2, 2, requires_grad=True)
        p4 = torch.rand(1, 1, 1, 1, requires_grad=True)
        loss, counts = fit.feature_loss((p3, p4), (nn.Identity(), nn.Identity()), [{}])
        self.assertEqual(loss.item(), 0)
        self.assertEqual(counts["gt"], 0)
        loss.backward()
        self.assertEqual(torch.count_nonzero(p3.grad).item(), 0)

    def test_flip_keeps_odd_padding_and_updates_the_mask(self):
        geo = ImageGeometry((2, 3), (2, 3), (4, 6), (1, 1))
        mask = torch.full((4, 6), 255, dtype=torch.uint8)
        mask[1:3, 1:4] = torch.tensor([[1, 2, 3], [4, 5, 6]])
        initial = {
            "image": mask.repeat(3, 1, 1).float(), "mask": mask,
            "boxes": torch.tensor([[1., 1., 2., 2.]]), "geometry": geo,
        }
        flipped = fit.training_view(initial, True)
        self.assertTrue(flipped["geometry"].flipped)
        self.assertTrue(torch.equal(flipped["image"][0], flipped["mask"].float()))
        self.assertEqual(flipped["mask"][1].tolist(), [255, 3, 2, 1, 255, 255])
        self.assertEqual(flipped["boxes"].tolist(), [[3., 1., 4., 2.]])
        self.assertEqual(initial["mask"][1].tolist(), [255, 1, 2, 3, 255, 255])


class ExportTest(unittest.TestCase):
    def test_export_preserves_frozen_values_and_inference_metadata(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2))
        named = dict(model.named_parameters())
        source = {"model": {k: v.clone() for k, v in model.state_dict().items()},
                  "format": "course-schema", "args": {"canvas": 512},
                  "joint_recipe": {"seg": "image_and_box"}, "epoch": 20}
        protocol = {"batch": 4, "seed": 42, "fkd": True, "start_sha": "0" * 64,
                    "epochs": 6, "provenance": {}}
        update = {"0.weight": named["0.weight"].detach() + 1,
                  "1.weight": named["1.weight"].detach() + 1}
        with tempfile.TemporaryDirectory() as folder:
            path = fit.checkpoint_path(folder, 1)
            torch.save({"epoch": 1, "protocol": protocol, "updated_parameters": update,
                        "history": {"optimizer_steps": 158}}, path)
            output = Path(folder) / "deploy.pth"
            with patch.object(fit, "groups", return_value=(
                    {"0.weight": named["0.weight"]}, {"1.weight": named["1.weight"]})):
                result = fit.export(model, folder, protocol, 1, output, source_checkpoint=source)
            exported = torch.load(output, map_location="cpu", weights_only=True)
        self.assertEqual(result["changed_tensors"], ["0.weight", "1.weight"])
        self.assertEqual(exported["format"], source["format"])
        self.assertEqual(exported["joint_recipe"], source["joint_recipe"])
        self.assertEqual(exported["args"], source["args"])
        self.assertTrue(torch.equal(exported["model"]["2.weight"], source["model"]["2.weight"]))
        self.assertEqual(set(exported["model"]), set(source["model"]))
        self.assertEqual(len(result["checkpoint_sha256"]), 64)


class ToyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Conv2d(3, 128, 1)
        self.heads = nn.Module()
        self.heads.detection = nn.Module()
        self.heads.detection.smooth = nn.ModuleList(nn.Conv2d(128, 128, 1) for _ in range(2))
        self.heads.detection.scales = nn.Parameter(torch.ones(2))
        self.heads.classification = nn.Linear(128, 2)
        self.heads.segmentation = nn.Conv2d(128, 2, 1)

    def forward(self, image, geometry):
        trunk = self.trunk(image)
        detector = self.heads.detection
        return {
            "detection": sum(layer(trunk).square().mean() for layer in detector.smooth),
            "classification": self.heads.classification(trunk.mean(dim=(2, 3))).square().mean(),
            "segmentation": self.heads.segmentation(trunk).square().mean(),
        }

    def compute_losses(self, outputs, _targets, _geometry):
        return {**outputs, "total": sum(outputs.values())}


class ToyDataset:
    train = False
    canvas = 512
    ids = ["only"]

    def __getitem__(self, _):
        return {"image_id": "only", "image": torch.ones(3, 1, 1),
                "mask": torch.ones(1, 1, dtype=torch.uint8), "boxes": torch.zeros(0, 4),
                "geometry": ImageGeometry((1, 1), (1, 1), (1, 1), (0, 0))}


class TrainingStateTest(unittest.TestCase):
    def test_profile_is_nonmutating_and_resumed_pair_matches_continuous_pair(self):
        model = ToyStudent()
        dataset = ToyDataset()
        source = {k: v.clone() for k, v in model.state_dict().items()}
        protocol = {"batch": 4, "seed": 42, "fkd": True, "start_sha": "0" * 64,
                    "epochs": 2, "provenance": {}}

        def fake_groups(student):
            parameters = dict(student.named_parameters())
            return ({k: v for k, v in parameters.items() if k.startswith("heads.detection.smooth")},
                    {k: v for k, v in parameters.items() if k.startswith("trunk.")})

        cache = types.SimpleNamespace(load_points=lambda *_: {0: points([0], [0], [[0, 1]])})
        with tempfile.TemporaryDirectory() as folder, patch.object(fit, "groups", fake_groups), \
                patch.object(fit, "PROFILE_STEPS", 1), patch.dict("sys.modules", {"feature_cache": cache}):
            probe = fit.profile(model, dataset, dataset.ids, "cache", [2, 2], batch=4,
                                seed=42, fkd=True, deadline=None)
            self.assertGreater(probe["independent_feature_head_grad_norm"], 0)
            self.assertTrue(all(torch.equal(source[k], v) for k, v in model.state_dict().items()))
            uninterrupted = Path(folder) / "uninterrupted"
            resumed = Path(folder) / "resumed"
            for arm_dir in (uninterrupted, resumed):
                model.load_state_dict(source)
                fit.train_epoch(model, dataset, dataset.ids, "cache", [2, 2], arm_dir, protocol, 1,
                                deadline=None)
                if arm_dir == resumed:
                    model.load_state_dict(source)
                fit.train_epoch(model, dataset, dataset.ids, "cache", [2, 2], arm_dir, protocol, 2,
                                deadline=None)
            a = torch.load(fit.checkpoint_path(uninterrupted, 2), weights_only=True)
            b = torch.load(fit.checkpoint_path(resumed, 2), weights_only=True)
            self.assertEqual(a["history"]["plan_sha256"], b["history"]["plan_sha256"])
            for key, tensor in a["updated_parameters"].items():
                self.assertTrue(torch.equal(tensor, b["updated_parameters"][key]))
            for key in ("heads.detection.scales", "heads.classification.weight", "heads.segmentation.weight"):
                self.assertTrue(torch.equal(model.state_dict()[key], source[key]))


if __name__ == "__main__":
    unittest.main()
