import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from teachers import (
    batches_for_update,
    execute_epoch,
    sample_segmentation_points,
    save_views,
    segmentation_loss,
)


class TeacherTests(unittest.TestCase):
    def test_sparse_points_respect_voc_ignore_and_are_balanced(self):
        labels = np.zeros((512, 512), dtype=np.uint8)
        labels[:, :256] = 3
        labels[:64] = 255
        first = sample_segmentation_points(labels, (128, 128), "example/original")
        repeated = sample_segmentation_points(labels, (128, 128), "example/original")
        self.assertTrue(np.array_equal(first, repeated))
        values = labels.reshape(128, 4, 128, 4)[:, 2, :, 2].flatten()[first]
        self.assertEqual(len(set(first)), 256)
        self.assertEqual(int((values == 3).sum()), 128)
        self.assertEqual(int((values == 0).sum()), 128)

    def test_sparse_points_fill_quota_and_skip_all_void_images(self):
        labels = np.full((32, 32), 255, dtype=np.uint8)
        self.assertEqual(sample_segmentation_points(labels, (8, 8), "sample").size, 0)
        labels[4:28, 4:28] = 0
        result = sample_segmentation_points(labels, (8, 8), "sample")
        self.assertEqual(result.size, 36)

    def test_tail_group_preserves_the_actual_sample_count(self):
        batches = [torch.zeros(4, 1), torch.zeros(4, 1), torch.zeros(1, 1)]
        groups = list(batches_for_update(batches, 2))
        self.assertEqual([sum(len(batch) for batch in group) for group in groups], [8, 1])

    def test_segmentation_loss_handles_all_void_without_nan(self):
        logits = torch.randn(1, 21, 2, 2, requires_grad=True)
        loss = segmentation_loss(logits, torch.full((1, 8, 8), 255))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_cache_keys_and_fp16_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.npz"
            save_views(path, "cls", np.ones(1024), np.zeros(1024))
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"original", "flip"})
                self.assertEqual(data["original"].dtype, np.float16)
            save_views(path, "seg", (np.array([3]), np.ones((1, 128))),
                       (np.array([], dtype=int), np.empty((0, 128))))
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files),
                                 {"original_points", "original_vectors", "flip_points", "flip_vectors"})
                self.assertEqual(data["flip_vectors"].shape, (0, 128))

    def test_train_epoch_profiles_tail_batch_and_updates_parameters(self):
        torch.manual_seed(42)
        images = torch.randn(5, 3, 8, 8)
        labels = torch.zeros((5, 8, 8), dtype=torch.long)
        labels[:, :4] = 2
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        model = nn.Conv2d(3, 21, 1)
        optimizer = torch.optim.AdamW([{"params": model.parameters(), "initial_lr": 1e-3}])
        before = model.weight.detach().clone()
        args = SimpleNamespace(batch=2, profile_steps=2, precision="fp32", task="seg",
                               deadline_unix=None, stop_file=None, profile_ready=None)
        score = execute_epoch(model, loader, optimizer, torch.amp.GradScaler("cuda", enabled=False),
                              torch.device("cpu"), args, 1, 4, 45)
        self.assertEqual((score["optimizer_steps"], score["profiled_images"], score["samples"]), (2, 1, 5))
        self.assertFalse(torch.equal(before, model.weight))


if __name__ == "__main__":
    unittest.main()
