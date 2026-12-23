"""Matched three-task continuation with optional sparse detector feature KD."""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from backbone_student import groups
from student import _save, _sync, _view, epoch_plan


EFFECTIVE_BATCH = 8
PROFILE_STEPS = 8
JOINT_RECIPE = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}


def training_view(sample, flip):
    view = _view(sample, flip)
    if not flip:
        return view
    left, top = view["geometry"].pad_xy
    height, width = view["geometry"].resized_size
    mask = sample["mask"].clone()
    content = mask[top:top + height, left:left + width]
    content.copy_(content.flip(-1))
    return {**view, "mask": mask}


def feature_loss(pyramid, adapters, matches):
    if len(pyramid) != 2 or len(adapters) != 2 or not matches:
        raise ValueError("Expected P3 and P4 and a nonempty image batch")
    if any(tensor.shape[0] != len(matches) for tensor in pyramid):
        raise ValueError("Feature and image counts differ")
    losses = []
    counts = {"images": 0, "gt": 0, "p3_points": 0, "p4_points": 0}
    zero = sum(features[:, :1, :1, :1].sum() for features in pyramid) * 0.0
    for image, row in enumerate(matches):
        distances, instances = [], []
        for level, (flat, gt, targets) in sorted(row.items()):
            if level not in (0, 1) or len(flat) != len(gt) or len(flat) != len(targets):
                raise ValueError("Invalid sparse teacher feature record")
            if not len(flat):
                continue
            features = pyramid[level][image].flatten(1).transpose(0, 1)
            if flat.min() < 0 or flat.max() >= len(features) or gt.min() < 0:
                raise ValueError("Cached point or XML instance is out of range")
            index = torch.as_tensor(flat, dtype=torch.long, device=features.device)
            selected = features.index_select(0, index)
            projected = adapters[level](selected[:, :, None, None]).flatten(1).float()
            teacher = torch.as_tensor(targets, dtype=torch.float32, device=features.device)
            if projected.shape != teacher.shape:
                raise ValueError("Adapter and teacher feature channels differ")
            difference = F.normalize(projected, dim=1, eps=1e-6) - F.normalize(teacher, dim=1, eps=1e-6)
            distances.append(difference.square().sum(dim=1))
            instances.append(gt)
            counts[("p3_points", "p4_points")[level]] += len(flat)
        if not distances:
            continue
        packed = torch.cat(distances)
        assigned_gt = np.concatenate(instances)
        unique_gt = np.unique(assigned_gt)
        # A small deterministic reduction avoids CUDA atomic summation by object.
        by_gt = [packed.index_select(0, torch.as_tensor(np.flatnonzero(assigned_gt == k),
                 dtype=torch.long, device=packed.device)).mean() for k in unique_gt]
        losses.append(torch.stack(by_gt).mean())
        counts["images"] += 1
        counts["gt"] += len(unique_gt)
    return (sum(losses, zero) / len(matches), counts)


def checkpoint_path(arm_dir, epoch):
    return Path(arm_dir) / f"epoch_{epoch:02d}.pth"


def _read_epoch(arm_dir, protocol, epoch):
    record = torch.load(checkpoint_path(arm_dir, epoch), map_location="cpu", weights_only=True)
    if record.get("protocol") != protocol or record.get("epoch") != epoch:
        raise ValueError("Resume epoch or locked training protocol differs")
    return record


def _snapshot(parameters):
    return {name: p.detach().cpu().clone() for name, p in parameters.items()}


@torch.no_grad()
def _restore(parameters, expected):
    if parameters.keys() != expected.keys():
        raise ValueError("Resume tensor names differ from the trainable groups")
    for name, value in expected.items():
        target = parameters[name]
        if target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(f"Invalid resume tensor shape or dtype: {name}")
        target.copy_(value)


def _deadline(deadline):
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("Feature KD reached the training deadline")


def _norm(grads):
    norms = [g.detach().float().norm() for g in grads if g is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def _batch_plan(ds, ids, seed, epoch, profile_steps):
    all_ids = list(ds.ids)
    if ds.train or ds.canvas != 512 or len(set(all_ids)) != len(all_ids):
        raise ValueError("Training requires the original-view 512-pixel dataset")
    index = {iid: j for j, iid in enumerate(all_ids)}
    if not ids or len(set(ids)) != len(ids) or set(ids) - index.keys():
        raise ValueError("Invalid IDs for this training dataset")
    views = [(ids[i], flip) for i, flip in epoch_plan(ids, seed, epoch)]
    if profile_steps is not None:
        desired = profile_steps * EFFECTIVE_BATCH
        views = (views * math.ceil(desired / len(views)))[:desired]
    plan_hash = hashlib.sha256(json.dumps(views, separators=(",", ":")).encode()).hexdigest()
    return [(index[iid], iid, flip) for iid, flip in views], plan_hash


def _train(model, ds, ids, cache_dir, channels, arm_dir, protocol, epoch, *, deadline, profile_steps=None):
    batch = protocol["batch"]
    fkd = protocol["fkd"]
    if batch not in (2, 4) or (fkd and (cache_dir is None or len(channels) != 2 or min(channels) <= 0)):
        raise ValueError("Invalid student batch size or teacher cache metadata")
    if not 1 <= epoch <= protocol["epochs"]:
        raise ValueError("Epoch lies outside the locked protocol")
    _deadline(deadline)
    ids = list(ids)
    if profile_steps is None and ids != list(ds.ids):
        raise ValueError("Full epochs require the complete ordered train split")
    plan, plan_digest = _batch_plan(ds, ids, protocol["seed"], epoch, profile_steps)
    head, block = groups(model)
    allowed = {**head, **block}
    detection = model.heads.detection
    device = next(model.parameters()).device
    if any(p.dtype != torch.float32 for p in allowed.values()):
        raise ValueError("Expected FP32 student parameters")
    started = time.perf_counter()
    before = _snapshot(allowed)
    committed = False
    hooks = []
    try:
        model.eval().requires_grad_(False)
        detection.train()
        for param in allowed.values():
            param.requires_grad_(True)
        optim_groups = [{"params": list(head.values()), "lr": 5e-5},
                        {"params": list(block.values()), "lr": 5e-6}]
        captured = {}
        adapters = None
        if fkd:
            from feature_cache import load_points

            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(protocol["seed"])
                adapters = nn.ModuleList(nn.Conv2d(128, count, 1, bias=False) for count in channels)
            adapters.to(device)
            optim_groups.append({"params": list(adapters.parameters()), "lr": 3e-4})
            for level in range(2):
                def capture(_module, _input, output, *, level=level):
                    captured[level] = output

                hooks.append(detection.smooth[level].register_forward_hook(capture))
        optimizer = torch.optim.AdamW(optim_groups, weight_decay=.01)
        if profile_steps is None:
            if checkpoint_path(arm_dir, epoch).exists():
                raise FileExistsError(f"Epoch {epoch} is already committed")
            if epoch > 1:
                saved = _read_epoch(arm_dir, protocol, epoch - 1)
                _restore(allowed, saved["updated_parameters"])
                if fkd:
                    adapters.load_state_dict(saved["adapters"], strict=True)
                optimizer.load_state_dict(saved["optimizer"])
                del saved
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sums, totals, first_step = {}, {}, {}
        seen = steps = 0
        independent_norm = None
        with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
            for pos in range(0, len(plan), EFFECTIVE_BATCH):
                window = plan[pos:pos + EFFECTIVE_BATCH]
                optimizer.zero_grad(set_to_none=True)
                for off in range(0, len(window), batch):
                    _deadline(deadline)
                    samples = []
                    for j, expected_id, flip in window[off:off + batch]:
                        sample = ds[j]
                        if sample["image_id"] != expected_id:
                            raise ValueError("Dataset image ordering drifted")
                        samples.append(training_view(sample, flip))
                    images = torch.stack([x["image"] for x in samples]).to(device=device, dtype=torch.float32)
                    geometry = [x["geometry"] for x in samples]
                    outputs = model(images, geometry)
                    losses = model.compute_losses(outputs, samples, geometry)
                    objective = losses["total"]
                    if fkd:
                        points = [load_points(cache_dir, x["image_id"], x["geometry"].flipped) for x in samples]
                        features = (captured.pop(0), captured.pop(1))
                        kd, counts = feature_loss(features, adapters, points)
                        if profile_steps is not None and independent_norm is None and counts["gt"]:
                            parameters = [detection.smooth[level].weight for level in range(2)]
                            independent_norm = _norm(torch.autograd.grad(kd, parameters, retain_graph=True,
                                                                         allow_unused=True))
                            if not math.isfinite(independent_norm) or independent_norm <= 0:
                                raise RuntimeError("Feature objective has no finite independent student gradient")
                        objective = objective + (0.05 if epoch == 1 else 0.10) * kd
                        losses["feature"] = kd
                        for k, v in counts.items():
                            totals[k] = totals.get(k, 0) + v
                        del kd, features, points
                    if not torch.isfinite(objective).item():
                        raise FloatingPointError("Nonfinite three-task training objective")
                    (objective * len(samples) / len(window)).backward()
                    losses["objective"] = objective
                    for k, value in losses.items():
                        sums[k] = sums.get(k, 0.0) + len(samples) * float(value.detach())
                    seen += len(samples)
                    del outputs, losses, objective, images
                if steps == 0:
                    for name, params in (("head", head), ("c3", block)):
                        norm = _norm(p.grad for p in params.values())
                        if not math.isfinite(norm) or norm <= 0:
                            raise RuntimeError(f"Missing or nonfinite {name} gradient")
                        first_step[name] = norm
                optimizer.step()
                steps += 1
        _sync(device)
        _deadline(deadline)
        elapsed = time.perf_counter() - started
        if seen != len(plan) or steps != math.ceil(len(plan) / EFFECTIVE_BATCH):
            raise RuntimeError("Incomplete paired training epoch")
        if profile_steps is not None and fkd and independent_norm is None:
            raise RuntimeError("Profile did not encounter any supported P3/P4 teacher targets")
        if any(not bool(torch.isfinite(p).all()) for p in allowed.values()):
            raise FloatingPointError("Training produced nonfinite deployable weights")
        history = {"epoch": epoch, "images": seen, "optimizer_steps": steps, "plan_sha256": plan_digest,
                   "elapsed_s": elapsed, "seconds_per_step": elapsed / steps,
                   "losses": {name: value / seen for name, value in sums.items()},
                   "counts": totals, "first_step_grad_norm": first_step,
                   "independent_feature_head_grad_norm": independent_norm,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0}
        if profile_steps is None:
            _save({"epoch": epoch, "protocol": protocol, "updated_parameters": _snapshot(allowed),
                   "adapters": _snapshot(adapters.state_dict()) if fkd else None,
                   "optimizer": optimizer.state_dict(), "history": history}, checkpoint_path(arm_dir, epoch))
            committed = True
        return history
    finally:
        for hook in hooks:
            hook.remove()
        if not committed:
            _restore(allowed, before)
        model.zero_grad(set_to_none=True)
        model.eval().requires_grad_(False)


def profile(model, ds, ids, cache_dir, channels, *, batch, seed, fkd, deadline):
    protocol = {"batch": batch, "seed": seed, "fkd": fkd, "epochs": 1}
    return _train(model, ds, ids, cache_dir, channels, None, protocol, 1,
                  deadline=deadline, profile_steps=PROFILE_STEPS)


def train_epoch(model, ds, ids, cache_dir, channels, arm_dir, protocol, epoch, *, deadline):
    return _train(model, ds, ids, cache_dir, channels, arm_dir, protocol, epoch, deadline=deadline)


def export(model, arm_dir, protocol, epoch, output, *, source_checkpoint):
    record = _read_epoch(arm_dir, protocol, epoch)
    head, block = groups(model)
    allowed = {**head, **block}
    _restore(allowed, record["updated_parameters"])
    model.eval().requires_grad_(False)
    source = source_checkpoint["model"]
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if state.keys() != source.keys():
        raise ValueError("Export weight keys differ from the original three-task checkpoint")
    changed = sorted(name for name, value in state.items() if not torch.equal(value, source[name]))
    if set(changed) - allowed.keys() or not all(set(changed) & group.keys() for group in (head, block)):
        raise ValueError("Export changed frozen state or did not update both trainable groups")
    metadata = {k: v for k, v in source_checkpoint.items() if k not in {"model", "metrics", "note"}}
    metadata.setdefault("format", "MultiTaskModel.state_dict(): backbone.* + heads.*")
    metadata.setdefault("joint_recipe", JOINT_RECIPE)
    proof = {"changed_tensors": changed, "frozen_tensors_verified": len(state) - len(allowed),
             "student_epochs": epoch, "optimizer_steps": epoch * record["history"]["optimizer_steps"],
             "start_sha256": protocol["start_sha"], "seed": protocol["seed"], "fkd": protocol["fkd"]}
    output = Path(output)
    _save({**metadata, **proof, "model": state}, output)
    checked = torch.load(output, map_location="cpu", weights_only=True)
    model.load_state_dict(checked["model"], strict=True)
    if any(not torch.equal(checked["model"][name], value) for name, value in state.items()):
        raise RuntimeError("Exported checkpoint differs from the verified student state")
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {**proof, "checkpoint_sha256": digest, "size_bytes": output.stat().st_size}
