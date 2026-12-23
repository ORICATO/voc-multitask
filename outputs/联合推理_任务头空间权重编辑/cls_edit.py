"""Distill training-time spatial evidence into two native VOC classifier rows."""

import math
import random

import torch
from torch.nn import functional as F


CLASSES = {"bottle": 4, "pottedplant": 15}  # zero-based classification indices
PREFIX = "heads.classification.classifier."


def _collect(model, ds, train_ids):
    # Include every training positive for either class, plus a fixed sample
    # of negatives. VOC difficult labels are excluded independently per class.
    positives, others = [], []
    for i, name in enumerate(train_ids):
        y = ds.classification[name]
        (positives if any(y[j] == 1 for j in CLASSES.values()) else others).append(i)
    rng = random.Random(72619)
    chosen = sorted(positives + rng.sample(others, min(160, len(others))))
    readout = model.heads.classification.classifier
    pooled = []
    hook = readout.register_forward_pre_hook(lambda _m, args: pooled.append(args[0].detach().cpu().double()))
    table = {name: [] for name in CLASSES}
    try:
        for start in range(0, len(chosen), 4):
            indices = chosen[start:start + 4]
            batch = [ds[i] for i in indices]
            if [s["image_id"] for s in batch] != [train_ids[i] for i in indices]:
                raise ValueError("Calibration dataset order differs from supplied training IDs")
            images = torch.stack([s["image"] for s in batch]).to(readout.weight)
            features = model.backbone(images)[-1]
            model.heads.classification(features, [s["geometry"] for s in batch])
            global_features = pooled.pop()
            for sample, feature, whole in zip(batch, features, global_features):
                h, w = feature.shape[-2:]
                for name, j in CLASSES.items():
                    y = int(sample["class_labels"][j])
                    if y == 0:
                        continue
                    record = dict(id=sample["image_id"], whole=whole, y=y, small=False)
                    if y == 1:
                        boxes = sample["boxes"][sample["labels"] == j + 1]
                        rh, rw = sample["geometry"].resized_size
                        if len(boxes):
                            area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(1).max()
                            record["small"] = float(area) < 0.05 * rh * rw
                        if record["small"]:
                            seg = sample["mask"]
                            masks = torch.stack([seg == j + 1, seg == 0]).float()
                            weights = F.adaptive_avg_pool2d(masks, (h, w)).flatten(1)
                            mass = weights.sum(1)
                            if bool((mass > 0).all()):
                                means = ((weights / mass[:, None]).to(feature.device)
                                         @ feature.flatten(1).T.float()).cpu().double()
                                record["region"], record["background"] = means.unbind()
                    table[name].append(record)
    finally:
        hook.remove()
    return table, [train_ids[i] for i in chosen]


def _update(rows, original, bias):
    """Solve a ridge regression for the change in the existing pooled-feature readout."""
    x = torch.stack([r["whole"] for r in rows])
    y = torch.tensor([r["y"] for r in rows])
    small = torch.tensor([r["small"] for r in rows])
    usable = [i for i, r in enumerate(rows) if "region" in r]
    if not usable or (y == -1).sum() < 2:
        raise ValueError("Need small positives with masks and at least two training negatives")
    neg = x[y == -1]
    center = neg.mean(0)
    spread = neg.std(0)
    spread = spread.clamp_min(max(1e-7, 0.25 * float(spread.median())))
    scale = spread * math.sqrt(x.shape[1])
    old = x @ original + bias
    region = torch.stack([rows[i]["region"] for i in usable])
    background = torch.stack([rows[i]["background"] for i in usable])
    # A local foreground response exceeding BOTH the whole-image and the same-image
    # background response is the only source of a positive whole-image residual.
    local_score = region @ original + bias
    bg_score = background @ original + bias
    evidence = (local_score - torch.maximum(old[usable], bg_score)).clamp_min(0)
    target = torch.zeros(len(rows), dtype=x.dtype)
    target[usable] = (0.35 * evidence).clamp(max=4.)
    weights = torch.ones_like(target)
    weights[usable] = 4.
    weights[(y == -1) & (old >= torch.quantile(old[y == -1], .8))] = 3.
    # Masked foreground vs. background contrasts constrain the same weight row.
    # Centering the background anchors preserves typical negative pooled logits.
    design = torch.cat(((x - center) / scale, (region - background) / scale,
                        (background - center) / scale))
    target = torch.cat((target, 0.25 * evidence.clamp(max=4.), torch.zeros_like(evidence)))
    weights = torch.cat((weights, torch.full_like(evidence, .5), torch.ones_like(evidence)))
    design = design * weights.sqrt()[:, None]
    gram = design @ design.T
    gram.diagonal().add_(1.0)
    dw = design.T @ torch.linalg.solve(gram, target * weights.sqrt()) / scale
    factor = min(1., float(.35 * original.norm() / dw.norm().clamp_min(1e-12)))
    dw *= factor
    db = -(center @ dw)
    # Keep every previously correct sampled training negative below the native
    # threshold. The model's configured decision threshold stays unchanged.
    safe = (y == -1) & (old < 0)
    if safe.any():
        db -= max(0., float((old[safe] + x[safe] @ dw + db).max()) + 0.0001)
    after = old + x @ dw + db
    stats = dict(positive=int((y == 1).sum()), negative=int((y == -1).sum()),
                 small_positive=int(small.sum()), usable_mask_pairs=len(usable),
                 small_ids=[rows[i]["id"] for i in usable], supported=int((evidence > 0).sum()),
                 mean_teacher_correction=float((0.35 * evidence).clamp(max=4.).mean()),
                 train_small_hit_before=int((small & (old >= 0)).sum()),
                 train_small_hit_after=int((small & (after >= 0)).sum()),
                 train_negative_fp_before=int(((y == -1) & (old >= 0)).sum()),
                 train_negative_fp_after=int(((y == -1) & (after >= 0)).sum()),
                 delta_weight_norm=float(dw.norm()), relative_weight_norm=float(dw.norm()/original.norm()),
                 delta_bias=float(db), norm_cap_scale=factor)
    if not torch.isfinite(dw).all() or not torch.isfinite(db):
        raise ValueError("Nonfinite classifier edit")
    return dw, db, stats


@torch.no_grad()
def build(model, ds, train_ids):
    ids = list(train_ids)
    if model.training or getattr(ds, "train", False) or len(ds) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Use eval-mode weights and unaugmented aligned training IDs")
    head = model.heads.classification.classifier
    if dict(model.named_parameters()).get(PREFIX + "weight") is not head.weight:
        raise ValueError("Unexpected classifier layout")
    records, selected = _collect(model, ds, ids)
    weight = head.weight.detach().cpu()
    bias = head.bias.detach().cpu()
    dw, db = torch.zeros_like(weight), torch.zeros_like(bias)
    stats = {"training_images_available": len(ids), "calibration_images": len(selected),
             "calibration_ids": selected, "classes": {},
             "method": "masked local C5 evidence to native GAP via weighted ridge residual",
             "small": "largest same-class box strictly below 5% of original image area",
             "evaluation": "training calibration counts only; original decision threshold"}
    for name, idx in CLASSES.items():
        w, b, s = _update(records[name], weight[idx].double(), bias[idx].double())
        dw[idx] = w.to(dw)
        db[idx] = b.to(db)
        stats["classes"][name] = s
    if not dw.any():
        raise ValueError("The original classifier provided no local correction on these training images")
    return {PREFIX + "weight": dw, PREFIX + "bias": db}, stats
