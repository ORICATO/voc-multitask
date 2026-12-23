"""Training-only, closed-form edits for the frozen round-four protocol."""
import math

import torch
from torch.utils.data import DataLoader

from data import VOCMultiTask, collate
from diagnose import pool, regions


CLS = "heads.classification.classifier."
C4 = "backbone.stages.2.blocks.26.mlp.fc2.weight"


def _collect(model, cfg, data, ids, route, device):
    """Keep global features for each valid image and paired local features for positives."""
    dataset = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"])
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
    record = {k: [] for k in ("global", "label", "z", "tail", "positive_indices",
                               "small", "region", "background", "out_contrast")}
    readout = model.heads.classification.classifier
    c4_layer = model.backbone.stages[2].blocks[-1].mlp.fc2
    captured = []
    hook = None
    if route == "backbone":
        hook = c4_layer.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        for images, _, geometry, samples in loader:
            captured.clear()
            features = model.backbone(images.to(device))
            c5 = features[-1]
            logits = model.heads.classification(c5, geometry)[:, 15]
            source = output = c5
            if route == "backbone":
                output = features[-2]
                source = captured[0]
                if source.shape[1:] != (c4_layer.in_features, *output.shape[-2:]):
                    source = source.permute(0, 3, 1, 2)
                assert source.shape[1:] == (c4_layer.in_features, *output.shape[-2:])
            for i, sample in enumerate(samples):
                label = int(sample["class_labels"][15])
                if label == 0:
                    continue
                valid, region = regions(sample, *source.shape[-2:], device)
                gap = pool(source[i], valid)
                record["global"].append(gap.cpu())
                record["z"].append(float(logits[i]))
                record["label"].append(label)
                if route == "pool":
                    field = torch.einsum("chw,c->hw", source[i], readout.weight[15]) + readout.bias[15]
                    cells = field[valid > 0.5]
                    if not len(cells):
                        cells = field[valid > 0]
                    count = max(1, math.ceil(.05 * len(cells)))
                    record["tail"].append(float(cells.topk(count).values.mean()))
                if label == 1 and region.sum() > 0 and (valid - region).sum() > 0:
                    boxes = sample["boxes"][sample["labels"] == 16]
                    box_area = (boxes[:, 2:] - boxes[:, :2]).prod(1).max().item()
                    h, w = sample["geometry"].resized_size
                    record["small"].append(box_area / (h*w) < .05)
                    record["positive_indices"].append(len(record["global"])-1)
                    record["region"].append(pool(source[i], region).cpu())
                    record["background"].append(pool(source[i], valid-region).cpu())
                    record["out_contrast"].append(
                        (pool(output[i], region)-pool(output[i], valid-region)).cpu())
    finally:
        if hook is not None:
            hook.remove()
    for k in ("global", "region", "background", "out_contrast"):
        record[k] = torch.stack(record[k]).double()
    for k in ("z", "tail"):
        record[k] = torch.tensor(record[k], dtype=torch.float64)
    for k in ("label", "positive_indices", "small"):
        record[k] = torch.tensor(record[k])
    assert record["small"].any() and (record["label"] == -1).sum() >= 64
    print("EDIT_TRAIN images", len(ids), "valid", len(record["label"]),
          "paired positives", len(record["small"]), "small", int(record["small"].sum()), flush=True)
    return record


def _pos_average(x, small):
    return .5 * x[small].mean(0) + .5 * x.mean(0)


def _pool_edits(model, r):
    """Recover a local plant direction and distill a local-response score into the same row."""
    head = model.heads.classification.classifier
    old_w, old_b = head.weight.detach().cpu(), head.bias.detach().cpu()
    original = old_w[15].double()
    x = r["global"]
    neg_mask = r["label"] == -1
    neg = x[neg_mask]
    hard = neg[r["z"][neg_mask].topk(64).indices]
    center = neg.mean(0)
    scale = neg.std(0).clamp_min(.1 * neg.std(0).median())
    xn = (x-center)/scale
    standardized_neg = xn[neg_mask]
    covariance = standardized_neg.T @ standardized_neg / len(neg)
    covariance.diagonal().add_(1.)
    small = r["small"]
    paired = _pos_average(r["region"] - r["background"], small)
    image_contrast = _pos_average(x[r["positive_indices"]], small) - .5*(center+hard.mean(0))
    local_w = torch.linalg.solve(covariance, paired/scale) / scale
    gap_w = torch.linalg.solve(covariance, image_contrast/scale) / scale
    # Analytical ridge approximation of the teacher's top-5%-of-valid-cells
    # score using only pooled features at inference. Difficult labels were excluded.
    sample_weight = torch.ones(len(x), dtype=torch.float64)
    sample_weight[r["positive_indices"]] = 3.
    sample_weight[r["positive_indices"][small]] = 5.
    sample_weight /= sample_weight.sum()
    mean_x = sample_weight @ xn
    centered = xn - mean_x
    gram = centered.T @ (sample_weight[:, None] * centered)
    gram.diagonal().add_(1.)
    tail_w = torch.linalg.solve(gram, centered.T @ (sample_weight * (r["tail"] - sample_weight @ r["tail"]))) / scale
    candidates = []
    old_std = (neg @ original).std()
    for name, direction in (("roi", local_w), ("small_gap", gap_w), ("local_teacher", tail_w)):
        direction = direction * (old_std / (neg @ direction).std().clamp_min(1e-8))
        for mix in (.45, .90):
            mixed = (1-mix)*original + mix*direction
            scores = x @ mixed
            # One operating point permits a small tail of training negatives;
            # the other protects the largest training negative and adds a margin
            # when the smallest positives and negative examples are separated.
            maximum = scores[neg_mask].max()
            margin = (torch.quantile(scores[r["positive_indices"][small]], .10) - maximum).clamp_min(0)
            for setting, cutoff in (("q995", torch.quantile(scores[neg_mask], .995)),
                                    ("guard", maximum + .25*margin)):
                w, b = old_w.clone(), old_b.clone()
                w[15] = mixed.to(w)
                b[15] = -cutoff
                candidates.append((f"{name}_{int(round(100*mix))}_{setting}",
                                   {CLS+"weight": w, CLS+"bias": b}))
    return candidates


def _backbone_edits(model, r):
    """Eight existing C4 hidden channels, gated by training foreground specificity."""
    weight = model.state_dict()[C4].detach().cpu()
    x, region, bg = r["global"], r["region"], r["background"]
    small = r["small"]
    neg = x[r["label"] == -1]
    hard = neg[r["z"][r["label"] == -1].topk(64).indices]
    contrast = _pos_average(region-bg, small)
    spread = (bg.var(0) + hard.var(0) + .1*region.square().mean(0)).clamp_min(1e-6).sqrt()
    cols = (contrast.abs()/spread).topk(8).indices
    standardized = [a[:, cols]/spread[cols] for a in (region, bg, hard, neg)]
    direction = _pos_average(r["out_contrast"], small)
    natural = r["out_contrast"].norm(dim=1).median()
    direction = direction / direction.norm().clamp_min(1e-10) * natural
    gamma = getattr(model.backbone.stages[2].blocks[-1], "gamma", None)
    if gamma is not None:
        g = gamma.detach().cpu().double()
        direction = torch.where(g.abs()>1e-8, direction/g, torch.zeros_like(g))
    candidates = []
    for penalty in (1., 4.):
        gram = .1*torch.eye(len(cols), dtype=torch.float64)
        rhs = torch.zeros(len(cols), dtype=torch.float64)
        for values, target, mass in zip(standardized, (1.,0.,0.,0.), (1.,1.,penalty,.25)):
            gram += mass * (values.T @ values) / len(values)
            rhs += mass * target * values.mean(0)
        gate = torch.linalg.solve(gram, rhs) / spread[cols]
        for strength in (.2,.6,1.2,2.4):
            delta = strength * torch.outer(direction,gate)
            delta *= min(1., float(4*weight[:,cols].norm() / delta.norm().clamp_min(1e-9)))
            edited = weight.clone()
            edited[:,cols] = (weight[:,cols].double() + delta).to(weight)
            candidates.append((f"c4_roi_neg{penalty:g}_gain{strength:g}", {C4: edited}))
    return candidates


@torch.inference_mode()
def propose(model, cfg, data, train_ids, route, device):
    if model.training or route not in ("pool","backbone") or len(set(train_ids)) != len(train_ids):
        raise ValueError("Expected an evaluation model, one diagnosed route and unique training IDs")
    r = _collect(model, cfg, data, train_ids, route, device)
    return _pool_edits(model, r) if route == "pool" else _backbone_edits(model, r)
