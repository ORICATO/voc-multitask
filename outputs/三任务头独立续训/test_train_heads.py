import copy
import json
import unittest
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Geometry:
    pad_xy: tuple = (1, 1)
    resized_size: tuple = (2, 4)
    canvas_size: tuple = (5, 7)
    flipped: bool = False


class Samples:
    train = False

    def __init__(self, count):
        self.ids = [f"image{i:02}" for i in range(count)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        mask = torch.full((5, 7), 255, dtype=torch.uint8)
        mask[1:3, 1:5] = torch.tensor([1, 2, 3, 4])
        image = torch.zeros(3, 5, 7)
        image[:, 1:3, 1:5] = mask[1:3, 1:5] + i
        return dict(image=image, image_id=self.ids[i], class_labels=torch.tensor([1.]),
                    boxes=torch.tensor([[1.25, 1., 3., 3.]]), labels=torch.tensor([1]),
                    mask=mask, geometry=Geometry())


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.))
        self.calls = 0

    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        self.calls += 1
        return (x*self.gain,) * 4


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(2.))

    def forward(self, c5, geometry):
        return self.w * c5[:, 0, 1, 1]

    def loss(self, pred, labels):
        return (pred - labels.flatten()).square().mean()


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.scales = nn.Parameter(torch.tensor(1.))

    def forward(self, maps):
        return maps[0][:, 0, 1, 1] * self.scales

    def losses(self, pred, targets, geometry):
        weight = torch.stack([t["boxes"][0,0] for t in targets]).to(pred)
        return dict(focal=(pred * weight).mean(), giou=pred.square().mean(), centerness=pred.abs().mean())


class Segmenter(Classifier):
    def forward(self, maps):
        return self.w * maps[0][:, 0, 1, 1]

    def loss(self, pred, masks, geometry):
        return (pred - masks[:, 1, 1].to(pred)).square().mean()


def create_model():
    m = nn.Module()
    m.backbone, m.heads = Backbone(), nn.Module()
    m.heads.classification, m.heads.detection, m.heads.segmentation = Classifier(), Detector(), Segmenter()
    return m


class TrainHeadsTests(unittest.TestCase):
    def test_joint_update_uses_one_global_clip_then_one_adam_step(self):
        from train_heads import HEADS, joint_optimizer_for, optimizers_for, train_epoch
        data, model = Samples(8), create_model()
        independent, oracle = copy.deepcopy(model), copy.deepcopy(model)
        reference = train_epoch(independent, data, optimizers_for(independent, HEADS), HEADS, 1, 4, 0, trace=True)
        expected = torch.optim.AdamW(oracle.heads.parameters(), lr=5e-5, weight_decay=.01)
        for head in HEADS:
            for name,p in getattr(oracle.heads,head).named_parameters():
                p.grad = reference['trace'][head]['grads'][name].clone()
        torch.nn.utils.clip_grad_norm_(oracle.heads.parameters(), 5.)
        expected.step()
        opts = joint_optimizer_for(model)
        stats = train_epoch(model,data,opts,HEADS,1,4,0,joint=True)
        self.assertEqual((stats['images'],stats['steps'],model.backbone.calls),(8,1,2))
        for p,q in zip(model.heads.parameters(),oracle.heads.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=0,atol=0)
            self.assertEqual(int(opts['joint'].state[p]['step']),1)
        self.assertEqual(model.backbone.gain.item(),1.)

    def test_flip_keeps_asymmetric_padding_and_transforms_the_three_targets(self):
        from train_heads import _flipped
        s = Samples(1)[0]
        t = _flipped(s)
        self.assertTrue(t["geometry"].flipped)
        self.assertEqual(t["geometry"].pad_xy, (1, 1))
        self.assertTrue(torch.equal(t["image"][0,1], torch.tensor([0.,4.,3.,2.,1.,0.,0.])))
        self.assertTrue(torch.equal(t["mask"][1], torch.tensor([255,4,3,2,1,255,255])))
        self.assertTrue(torch.equal(t["boxes"], torch.tensor([[3.,1.,4.75,3.]])))
        self.assertTrue(torch.equal(t["class_labels"], s["class_labels"]))
        self.assertFalse(s["geometry"].flipped)
        self.assertEqual(s["mask"][1,1].item(), 1)

    def test_shared_matches_independent_through_short_tail_including_unclipped_trace(self):
        from train_heads import HEADS, optimizers_for, train_epoch
        data, model = Samples(10), create_model()
        initial = copy.deepcopy(model)
        opt = optimizers_for(model, HEADS)
        shared = train_epoch(model, data, opt, HEADS, 1, 2, 0, trace=True)
        self.assertEqual((model.backbone.calls, shared["images"], shared["steps"]), (5, 10, 2))
        self.assertFalse(model.backbone.gain.requires_grad)
        self.assertTrue(torch.equal(model.backbone.gain, initial.backbone.gain))
        self.assertGreater(float(shared["trace"]["detection"]["grads"]["scales"].abs()), 5)
        for name in HEADS:
            individual = copy.deepcopy(initial)
            opts = optimizers_for(individual, (name,))
            own = train_epoch(individual, data, opts, (name,), 1, 2, 0, trace=True)
            self.assertEqual(own["order_sha256"], shared["order_sha256"])
            a, b = own["trace"][name], shared["trace"][name]
            self.assertTrue(torch.equal(a["loss"], b["loss"]))
            for field in ("grads", "parameters"):
                for k, v in a[field].items():
                    self.assertTrue(torch.equal(v, b[field][k]))
            for k, v in getattr(model.heads, name).state_dict().items():
                self.assertTrue(torch.equal(v, getattr(individual.heads, name).state_dict()[k]))
            for inactive in set(HEADS)-{name}:
                self.assertFalse(any(p.requires_grad for p in getattr(individual.heads, inactive).parameters()))

    def test_warmup_updates_are_excluded_from_accounting(self):
        from train_heads import optimizers_for, train_epoch
        m, data = create_model(), Samples(20)
        active = ("detection",)
        opts = optimizers_for(m, active)
        stats = train_epoch(m, data, opts, active, 2, 4, 0, warmup=1, steps=1)
        self.assertEqual((stats["images"], stats["steps"], m.backbone.calls), (8, 1, 4))
        self.assertEqual(opts["detection"].state[m.heads.detection.scales]["step"].item(), 2)
        self.assertGreaterEqual(stats["timed_end_unix"], stats["timed_start_unix"])
        self.assertGreaterEqual(stats["data_wait_seconds"], 0)
        json.dumps(stats, allow_nan=False)

    def test_worker_prefetch_keeps_order_and_short_tail_updates(self):
        from train_heads import optimizers_for, train_epoch
        data, initial = Samples(11), create_model()
        active = ("detection",)
        runs = []
        for workers in (0, 1):
            model = copy.deepcopy(initial)
            opts = optimizers_for(model, active)
            stats = train_epoch(model, data, opts, active, 2, 4, workers)
            runs.append((stats["order_sha256"], stats["losses"], model.heads.detection.scales.item()))
        self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()
