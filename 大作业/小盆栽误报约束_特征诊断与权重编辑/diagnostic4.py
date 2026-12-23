"""Compare train-calibrated regional evidence at C4/C5 with the actual C5 head."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import VOCMultiTask, collate
from diagnose import area_grid, matched_background, pool, regions
from evaluation import apply_rule


def _batches(data, ids, cfg):
    ds = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"])
    return DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)


def _negative_windows(feature, geometry):
    # Nine fixed normalized positions. Every sampled patch covers 1/64 of
    # the unpadded image. Use identical input-space rectangles for both stages.
    h, w = geometry.resized_size
    left, top = geometry.pad_xy
    rows = []
    for cy in (.2, .5, .8):
        for cx in (.2, .5, .8):
            rect = [[left+(cx-1/16)*w, top+(cy-1/16)*h,
                     left+(cx+1/16)*w, top+(cy+1/16)*h]]
            mask = area_grid(geometry, *feature.shape[-2:], rect).to(feature.device)
            rows.append(pool(feature, mask).cpu().numpy())
    return rows


def _fit_probe(train):
    # Diagonal regularized discriminant from the same labelled train cases.
    # Convert its score to units of hard-negative patch standard deviation.
    roi, bg, neg = [np.asarray(train[g], dtype=np.float64) for g in ("roi", "bg", "neg")]
    if min(len(roi), len(bg), len(neg)) < 2:
        raise ValueError("Insufficient calibration regions")
    variance = (roi.var(0) + bg.var(0) + neg.var(0)) / 3
    direction = (roi.mean(0) - (bg.mean(0)+neg.mean(0))/2) / (
        variance + max(variance.mean()*.1, 1e-10))
    scores = neg @ direction
    sd = float(scores.std())
    if sd <= 1e-10:
        raise ValueError("Constant negative-patch scores")
    weight, offset = direction/sd, -scores.mean()/sd
    threshold = float(np.quantile(scores/sd + offset, .95))
    return weight, float(offset), threshold


def _read_probe(probe, region_vectors):
    w, b, q95 = probe
    scores = {name: float(vec.cpu().numpy() @ w + b) for name, vec in region_vectors.items()}
    scores["roi_minus_matched_bg"] = scores["roi"] - scores["matched_bg"]
    scores["exceeds_train_neg_q95"] = scores["roi"] > q95
    return scores


@torch.inference_mode()
def analyze(model, cfg, data, train_cal_ids, dev_rows, device):
    names = ("C4", "C5")
    train_ids = list(train_cal_ids)
    if set(train_ids).intersection(r["id"] for r in dev_rows):
        raise ValueError("Calibration and development IDs overlap")
    missed = {r["id"]: r for r in dev_rows
              if r["small"] and r["label"] == 1 and not apply_rule(r, detection=.5)}
    train = {s: {"roi": [], "bg": [], "neg": []} for s in names}
    counts = {1: 0, -1: 0}
    for images, _, geometry, samples in _batches(data, train_ids, cfg):
        feats = model.backbone(images.to(device))[-2:]
        for j, sample in enumerate(samples):
            label = int(sample["class_labels"][15])
            counts[label] += 1
            for name, stage in zip(names, feats):
                feature = stage[j]
                if label == -1:
                    train[name]["neg"].extend(_negative_windows(feature, geometry[j]))
                    continue
                valid, roi = regions(sample, *feature.shape[-2:], device)
                background = matched_background(roi, valid)
                if background is not None:
                    train[name]["roi"].append(pool(feature, roi).cpu().numpy())
                    train[name]["bg"].append(pool(feature, background).cpu().numpy())
    if counts != {1: 55, -1: 64}:
        raise ValueError(f"Unexpected training calibration composition: {counts}")
    probes = {name: _fit_probe(train[name]) for name in names}
    calibration = {name: {"n_foreground_background_pairs": len(train[name]["roi"]),
                          "n_negative_patches": len(train[name]["neg"]),
                          "negative_q95_z": probes[name][2]} for name in names}
    head = model.heads.classification
    cases = []
    for images, _, geometry, samples in _batches(data, list(missed), cfg):
        feats = model.backbone(images.to(device))[-2:]
        logits = head(feats[-1], geometry)[:, 15]
        fields = torch.einsum("bchw,c->bhw", feats[-1], head.classifier.weight[15]) + head.classifier.bias[15]
        for j, sample in enumerate(samples):
            iid = sample["image_id"]
            baseline = missed[iid]
            row = dict(id=iid, box_fraction=baseline["max_gt_area_fraction"],
                       det_score=baseline["det"], cls_prob=baseline["prob"], stages={})
            for name, stage in zip(names, feats):
                feature = stage[j]
                valid, roi = regions(sample, *feature.shape[-2:], device)
                bg = matched_background(roi, valid)
                if bg is None:
                    raise ValueError(f"No matched background for small target {iid}")
                refs = {"roi": roi, "matched_bg": bg, "outside": valid-roi, "global": valid}
                vectors = {k: pool(feature, mask) for k, mask in refs.items()}
                row["stages"][name] = _read_probe(probes[name], vectors)
                row["stages"][name]["roi_cell_equivalents"] = float(roi.sum())
                if name == "C5":
                    field = fields[j]
                    actual = {k: float(pool(field, mask)) for k, mask in refs.items()}
                    actual["image_logit"] = float(logits[j])
                    frac = float(roi.sum()/valid.sum())
                    actual["roi_fraction"] = frac
                    actual["reconstruction_error"] = abs(actual["image_logit"]-actual["global"])
                    actual["mixture_error"] = abs(frac*actual["roi"]+(1-frac)*actual["outside"]-actual["global"])
                    if max(actual["reconstruction_error"], actual["mixture_error"]) >= 1e-4:
                        raise ValueError(f"C5 logit reconstruction failed for {iid}")
                    if abs(float(logits[j].sigmoid()) - baseline["prob"]) > 1e-4:
                        raise ValueError(f"Fresh diagnosis disagrees with baseline probability for {iid}")
                    row["c5_actual"] = actual
            z = row["c5_actual"]
            pooled_away = z["image_logit"] < 0 and z["roi"] >= 0 and z["roi"] > z["matched_bg"]
            row["pool_evidence"] = pooled_away
            c4, c5 = [row["stages"][n]["exceeds_train_neg_q95"]
                      and row["stages"][n]["roi_minus_matched_bg"] > 0 for n in names]
            row["probe_pattern"] = ("both" if c4 and c5 else "C4_only" if c4
                                    else "C5_only" if c5 else "neither")
            cases.append(row)
    count = sum(r["pool_evidence"] for r in cases)
    return dict(route="pool" if cases and count*2 >= len(cases) else "backbone",
                route_rule="At least half the fusion-missed small cases have C5 ROI logit >= 0, ROI > matched background, and whole-image logit < 0.",
                calibration=calibration, n_train_positive=counts[1], n_train_negative=counts[-1],
                probe_description="A separate diagonal discriminant at each layer fits paired train foreground/background and hard-negative regions. Scores are in train negative-patch standard deviations, using nine patches of area 1/64 per negative image; q95 is a descriptive reference. A weak probe is not proof of missing information.",
                n_dev=len(dev_rows), n_missed=len(cases), n_pool_evidence=count,
                cases=cases)
