"""Independently optimize native VOC heads from one frozen backbone forward per microbatch."""

import hashlib
import json
import math
import os
import random
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


HEADS = ("classification", "detection", "segmentation")
EFFECTIVE_BATCH = 8
SEED = 42


def _active_names(active):
    names = (active,) if isinstance(active, str) else tuple(active)
    if not names or len(set(names)) != len(names) or not set(names) <= set(HEADS):
        raise ValueError(f"Unknown, empty or repeated active heads: {names}")
    return tuple(name for name in HEADS if name in names)


def _configure(model, names):
    model.eval().requires_grad_(False)
    for name in names:
        getattr(model.heads, name).train().requires_grad_(True)


def optimizers_for(model, active):
    """Create one independent AdamW state per active head, including detection scales."""
    names = _active_names(active)
    _configure(model, names)
    return {name: torch.optim.AdamW(getattr(model.heads, name).parameters(), lr=5e-5, weight_decay=.01)
            for name in names}


def joint_optimizer_for(model):
    """Use one AdamW over all three native heads and keep the backbone frozen."""
    _configure(model, HEADS)
    return {"joint": torch.optim.AdamW(model.heads.parameters(), lr=5e-5, weight_decay=.01)}


def _flipped(sample):
    geo = sample["geometry"]
    left, top = geo.pad_xy
    h, w = geo.resized_size
    view = dict(sample, geometry=replace(geo, flipped=True))
    for key in ("image", "mask"):
        canvas = sample[key].clone()
        content = canvas[..., top:top+h, left:left+w]
        content.copy_(content.flip(-1))
        view[key] = canvas
    boxes = sample["boxes"].clone()
    boxes[:, [0, 2]] = (2 * left + w) - sample["boxes"][:, [2, 0]]
    view["boxes"] = boxes
    return view


def _plan(ids, epoch):
    indices = list(range(len(ids)))
    random.Random(f"voc-student-shuffle/{SEED}/{epoch}").shuffle(indices)
    return [(i, bool(hashlib.sha256(f"voc-student-flip/{SEED}/{epoch}/{ids[i]}".encode()).digest()[0] & 1))
            for i in indices]


def _order_hash(ids, plan):
    pairs = [[ids[i], flip] for i, flip in plan]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


class _Views(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, choice):
        index, flip = choice
        sample = self.dataset[index]
        if sample["image_id"] != self.dataset.ids[index] or sample["geometry"].flipped:
            raise ValueError("Course dataset must return the scheduled ID with no prior augmentation")
        return _flipped(sample) if flip else sample


def _pack(samples, names):
    batch = {"images": torch.stack([s["image"] for s in samples]),
             "geometry": [s["geometry"] for s in samples]}
    if "classification" in names:
        batch["class_labels"] = torch.stack([s["class_labels"] for s in samples])
    if "detection" in names:
        batch["targets"] = [{k: s[k] for k in ("boxes", "labels")} for s in samples]
    if "segmentation" in names:
        batch["masks"] = torch.stack([s["mask"] for s in samples])
    return batch


def _native_loss(name, head, features, batch, device):
    geo = batch["geometry"]
    if name == "classification":
        return head.loss(head(features[-1], geo), batch["class_labels"].to(device, non_blocking=True))
    if name == "segmentation":
        return head.loss(head(features), batch["masks"].to(device, non_blocking=True), geo)
    parts = head.losses(head(features), batch["targets"], geo)
    return parts["focal"] + parts["giou"] + parts["centerness"]


def _profile_barrier():
    ready, go = os.getenv("HEAD_PROFILE_READY"), os.getenv("HEAD_PROFILE_GO")
    if not ready and not go:
        return
    if not ready or not go:
        raise ValueError("Set both HEAD_PROFILE_READY and HEAD_PROFILE_GO")
    ready, go = Path(ready), Path(go)
    ready.parent.mkdir(parents=True, exist_ok=True)
    pending = ready.with_name(f"{ready.name}.{os.getpid()}.tmp")
    pending.write_text(json.dumps({"pid": os.getpid(), "ready_unix": time.time()}), encoding="utf-8")
    pending.replace(ready)
    deadline = time.monotonic() + float(os.getenv("HEAD_PROFILE_TIMEOUT", "300"))
    while not go.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for benchmark release file {go}")
        time.sleep(.025)


def train_epoch(model, dataset, optimizers, active, epoch, physical, workers, *, warmup=0, steps=None, trace=False,
                joint=False):
    """Run warmup updates then time up to steps updates (None means all remaining).

    Native losses are computed per physical batch and weighted by image count within
    each optimizer batch, including the final short batch. Order hashes include IDs
    and flips. With trace=True the first *actual* update also returns CPU tensors.
    """
    names = _active_names(active)
    ids = list(dataset.ids)
    if (dataset.train or not ids or len(ids) != len(dataset) or len(set(ids)) != len(ids)
            or physical not in (1, 2, 4, 8) or epoch < 1 or workers < 0 or warmup < 0):
        raise ValueError("Expected unaugmented unique IDs, one-based epoch, valid physical batch and workers")
    available_steps = math.ceil(len(ids) / EFFECTIVE_BATCH)
    measured_steps = available_steps-warmup if steps is None else steps
    if measured_steps < 1 or warmup + measured_steps > available_steps:
        raise ValueError("Requested updates exceed the epoch or leave no measured steps")
    _configure(model, names)
    heads = {name: getattr(model.heads, name) for name in names}
    if joint and names != HEADS:
        raise ValueError("Joint optimization requires all three heads")
    groups = {"joint": model.heads} if joint else heads
    if set(optimizers) != set(groups):
        raise ValueError("Optimizer groups do not match the selected training mode")
    for name, head in groups.items():
        owned = [p for g in optimizers[name].param_groups for p in g["params"]]
        if len(owned) != len(set(map(id, owned))) or set(map(id, owned)) != set(map(id, head.parameters())):
            raise ValueError(f"Optimizer parameters differ from head {name}")
    device = next(model.parameters()).device
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("FP32 model required")
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    plan = _plan(ids, epoch)[:(warmup+measured_steps)*EFFECTIVE_BATCH]
    measured_plan = plan[warmup*EFFECTIVE_BATCH:]
    loader = DataLoader(_Views(dataset), sampler=plan, batch_size=physical, num_workers=workers,
                        generator=torch.Generator().manual_seed(SEED+epoch), pin_memory=cuda,
                        collate_fn=partial(_pack, names=names))
    batches = iter(loader)
    totals = {name: torch.zeros((), device=device) for name in names}
    trace_result = {}
    wait_seconds = 0.
    with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        for update in range(warmup + measured_steps):
            if update == warmup:
                if cuda:
                    torch.cuda.synchronize(device)
                _profile_barrier()
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                timed_start_unix = time.time()
                started = time.monotonic()
            n = min(EFFECTIVE_BATCH, len(plan)-update*EFFECTIVE_BATCH)
            record = trace and update == 0
            accumulated = {name: torch.zeros((), device=device) for name in names}
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            for _ in range(math.ceil(n/physical)):
                wait = time.monotonic()
                batch = next(batches)
                if update >= warmup:
                    wait_seconds += time.monotonic() - wait
                images = batch["images"].to(device, non_blocking=True)
                with torch.no_grad():
                    features = model.backbone(images)
                losses = []
                for name, head in heads.items():
                    loss = _native_loss(name, head, features, batch, device)
                    if joint:
                        losses.append(loss)
                    else:
                        (loss * (len(images)/n)).backward()
                    accumulated[name].add_(loss.detach(), alpha=len(images))
                if joint:
                    (sum(losses) * (len(images)/n)).backward()
                del features
            if record:
                for name, head in heads.items():
                    trace_result[name] = dict(loss=(accumulated[name]/n).detach().cpu().clone(),
                                              grads={k: p.grad.detach().cpu().clone() if p.grad is not None else None
                                                     for k,p in head.named_parameters()})
            for name, head in groups.items():
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
                optimizers[name].step()
            for name, head in heads.items():
                if record:
                    trace_result[name]["parameters"] = {k:p.detach().cpu().clone() for k,p in head.named_parameters()}
                if update >= warmup:
                    totals[name].add_(accumulated[name])
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.monotonic()-started
    timed_end_unix = time.time()
    order_hash = _order_hash(ids, plan)
    stats = dict(epoch=epoch, images=len(measured_plan), steps=measured_steps, seconds=seconds,
                 timed_start_unix=timed_start_unix, timed_end_unix=timed_end_unix, data_wait_seconds=wait_seconds,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else 0,
                 order_sha256=order_hash, training_order_sha256=order_hash,
                 timed_order_sha256=_order_hash(ids, measured_plan),
                 losses={name:float(total)/len(measured_plan) for name,total in totals.items()})
    if trace:
        stats["trace"] = trace_result
    return stats
