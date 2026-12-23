"""Fit, lock and evaluate five potted-plant classifier edits on frozen C5 features."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


TARGET = 15
SEED = 42
METHODS = {
    "A": "原始分类头", "B": "只调整分类阈值", "C": "带原权重约束的单行微调",
    "D": "固定公式编辑", "E": "Codex 生成程序",
}


def save_json(path, data):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_programs(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    hashes = manifest["files"]
    programs = {}
    for name in ("e1", "e2", "e3", "e4"):
        filename = name + ".py"
        code = (folder / filename).read_bytes()
        if hashlib.sha256(code).hexdigest() != hashes[filename].lower():
            raise ValueError(f"{filename} differs from the sealed candidate manifest")
        # Compile and execute the exact hashed bytes, not a possibly cached module.
        namespace = {"__name__": name}
        exec(compile(code, filename, "exec"), namespace)
        programs[name] = namespace["propose"]
    return manifest, programs


def load_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {k: archive[k] for k in ("X", "W", "b", "labels", "ids", "logits", "small", "is_val")}
    x, w = result["X"], result["W"]
    n = len(x)
    if x.shape != (n, 1024) or w.shape != (20, 1024) or result["b"].shape != (20,):
        raise ValueError("Unexpected feature or classifier shape")
    if result["logits"].shape != (n, 20) or result["labels"].shape != (n, 20):
        raise ValueError("Unexpected cached logits or label shape")
    for k in ("is_val", "small", "ids"):
        if result[k].shape != (n,):
            raise ValueError(f"Unexpected {k} shape")
    for k in ("is_val", "small"):
        if not np.isin(result[k], (False, True)).all():
            raise ValueError(f"Invalid flags in {k}")
        result[k] = result[k].astype(bool)
    result["ids"] = result["ids"].astype(str)
    if len(set(result["ids"])) != n or not np.isin(result["labels"], (-1, 0, 1)).all():
        raise ValueError("Duplicate image ID or invalid labels")
    if not all(np.isfinite(result[k]).all() for k in ("X", "W", "b", "logits")):
        raise ValueError("Nonfinite cache")
    if result["is_val"].sum() != 315 or (~result["is_val"]).sum() != 1258:
        raise ValueError("Expected the original epoch-21 split")
    return result


def average_precision(y, z):
    """Non-interpolated classification AP, integrating tied scores as a group."""
    truth = y == 1
    if not truth.any():
        raise ValueError("AP needs at least one positive")
    order = np.argsort(-z, kind="stable")
    cumulative = truth[order].cumsum()
    ends = np.flatnonzero(np.r_[z[order][1:] != z[order][:-1], True])
    found = cumulative[ends]
    return float((np.diff(np.r_[0, found]) * found / (ends + 1)).sum() / found[-1])


def counts(y, pred):
    true = y == 1
    tp = int((true & pred).sum())
    fp = int(((y == -1) & pred).sum())
    fn = int((true & ~pred).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def score(y, z, threshold):
    valid = y != 0
    out = counts(y[valid], expit(z[valid]) >= threshold)
    out["ap"] = average_precision(y[valid], z[valid])
    return out


def split_training(ids, y, small, train):
    rng = np.random.default_rng(SEED)
    group = np.where(y == 1, np.where(small, 3, 2), np.where(y == -1, 1, 0))
    folds = np.full(len(ids), -1, dtype=int)
    for label in range(4):
        part = train[group[train] == label]
        part = part[np.argsort(ids[part], kind="stable")]
        rng.shuffle(part)
        for i, sub in enumerate(np.array_split(part, 5)):
            folds[sub] = i
    return folds


def balanced_fit(xp, xn, w, b, strength):
    """Equal class-weight logistic loss + lambda/2 * (||delta_w||^2 + delta_b^2)."""
    mat = np.vstack([xp, xn])
    design = np.column_stack((mat, np.ones(len(mat))))
    y = np.r_[np.ones(len(xp)), np.zeros(len(xn))]
    weights = np.where(y == 1, .5 / len(xp), .5 / len(xn))
    baseline = mat @ w + b

    def objective(delta):
        z = baseline + design @ delta
        loss = weights @ np.logaddexp(0., np.where(y == 1, -z, z))
        loss += .5 * strength * (delta @ delta)
        grad = design.T @ (weights * (expit(z) - y)) + strength * delta
        return loss, grad

    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7})
    if not result.success:
        raise ValueError(f"optimizer: {result.message}")
    return result.x[:-1], result.x[-1]


def candidates():
    settings = {"A": [("identity", 0.)]}
    settings["B"] = [("threshold", i / 10) for i in range(1, 10)]
    settings["C"] = [("identity", 0.)] + [("logistic", float(v)) for v in np.logspace(-3, 2, 8)]
    settings["D"] = [("identity", 0.)] + [("mean_difference", v) for v in (.125, .25, .5, .75, 1., 1.5, 2., 3.)]
    settings["E"] = [("identity", 0.)] + [(n, a) for n in ("e1", "e2", "e3", "e4") for a in (.5, 1.5)]
    return [(g, i, name, scale) for g, items in settings.items() for i, (name, scale) in enumerate(items)]


class Fold:
    def __init__(self, x, y, original, small, ids, fit, w, b, programs):
        valid = fit[y[fit] != 0]
        pos = valid[(y[valid] == 1) & (small[valid] | (original[valid] < 0))]
        neg = valid[y[valid] == -1]
        # Break tied negative logits by image ID, independently of archive order.
        neg = neg[np.lexsort((ids[neg], -original[neg]))][:64]
        if not len(pos) or len(neg) != 64:
            raise ValueError("Insufficient editable examples")
        self.x, self.xp, self.xn = x[valid], x[pos], x[neg]
        self.w, self.b, self.programs = w, b, programs
        self.directions = {}
        self.trace = {"fit_valid": int(len(valid)), "positives": ids[pos].tolist(),
                      "hard_negatives": ids[neg].tolist(), "small_positives": int(small[pos].sum()),
                      "missed_positives": int((original[pos] < 0).sum())}

    def direction(self, name):
        if name not in self.directions:
            if name == "mean_difference":
                dw = self.xp.mean(0) - self.xn.mean(0)
                db = -(self.xn.mean(0) @ dw)
            else:
                # Each candidate sees a private copy of the same fold examples.
                dw, db = self.programs[name](self.w.copy(), self.b, self.xp.copy(), self.xn.copy())
            dw, db = np.asarray(dw, dtype=np.float64), np.asarray(db, dtype=np.float64)
            if dw.shape != self.w.shape or db.size != 1 or not np.isfinite(dw).all() or not np.isfinite(db).all():
                raise ValueError("Program returned invalid weight or bias")
            db = db.item()
            rms = np.sqrt(np.mean(np.square(self.x @ dw + db)))
            if not np.isfinite(rms) or rms < 1e-12:
                raise ValueError("Degenerate direction")
            self.directions[name] = (dw / rms, db / rms)
        return self.directions[name]

    def patch(self, candidate):
        _, _, name, scale = candidate
        threshold = .5
        if name in ("identity", "threshold"):
            dw, db = np.zeros_like(self.w), 0.
            if name == "threshold":
                threshold = scale
        elif name == "logistic":
            dw, db = balanced_fit(self.xp, self.xn, self.w, self.b, scale)
        else:
            dw, db = self.direction(name)
            dw, db = scale * dw, scale * db
        # Freeze the delta that is actually installable on FP32 checkpoint tensors.
        dw = (self.w + dw).astype(np.float32).astype(np.float64) - self.w
        db = float(np.float32(self.b + db)) - self.b
        if not np.isfinite(dw).all() or not np.isfinite(db):
            raise ValueError("Nonfinite checkpoint edit")
        return dw, db, threshold


def candidate_info(candidate):
    group, index, name, scale = candidate
    return {"group": group, "index": index, "rule": name, "setting": scale}


def select_edits(x, y, original, small, ids, train, w, b, programs, out, manifest):
    folds = split_training(ids, y, small, train)
    configs = candidates()
    scores = {c: [] for c in configs}
    fit_trace, records = [], []
    for i in range(5):
        fit = train[folds[train] != i]
        held = train[folds[train] == i]
        fold = Fold(x, y, original, small, ids, fit, w, b, programs)
        fit_trace.append({"fold": i, "held_ids": ids[held].tolist(), **fold.trace})
        for c in configs:
            record = {"fold": i, **candidate_info(c), "ap": None, "f1": None, "delta_norm": None, "error": ""}
            try:
                dw, db, threshold = fold.patch(c)
                stats = score(y[held], original[held] + x[held] @ dw + db, threshold)
                norm = float(np.sqrt(dw @ dw + db * db))
                record.update(ap=stats["ap"], f1=stats["f1"], delta_norm=norm)
                scores[c].append((stats["ap"], stats["f1"], norm))
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            records.append(record)
    save_csv(out / "fold_results.csv", records)
    final = Fold(x, y, original, small, ids, train, w, b, programs)
    choices, patches, refit_failures, summaries = {}, {}, [], []
    for group in METHODS:
        ranked = []
        for c in [c for c in configs if c[0] == group]:
            valid = scores[c]
            row = {**candidate_info(c), "valid_folds": len(valid)}
            if len(valid) == 5:
                ap, f1, norm = np.mean(valid, axis=0).tolist()
                row.update(mean_ap=ap, mean_f1=f1, mean_delta_norm=norm)
                if group == "B":
                    key = (-round(f1, 12), abs(c[3] - .5), c[1])
                else:
                    key = (-round(ap, 12), -round(f1, 12), norm, c[1])
                ranked.append((key, c, row))
            summaries.append(row)
        for _, c, row in sorted(ranked):
            try:
                patches[group] = final.patch(c)
                choices[group] = row
                break
            except Exception as exc:
                refit_failures.append({**candidate_info(c), "error": f"{type(exc).__name__}: {exc}"})
        if group not in choices:
            raise RuntimeError(f"No valid candidate in {group}")
    lock = {
        "seed": SEED, "selection": choices, "folds": fit_trace, "final_edit_set": final.trace,
        "all_candidates": summaries, "refit_failures": refit_failures, "manifest": manifest,
        "ap": "Non-interpolated, descending raw target logit, tied scores grouped; difficult labels excluded.",
        "normalization": "D/E score delta divided by RMS over all fit images with a valid target label.",
        "logistic": "Equal positive/negative total weights, lambda/2 times squared L2 shift of weight and bias.",
    }
    save_json(out / "selection.json", lock)
    np.savez(out / "patches.npz", **{f"{g}_{field}": value for g, patch in patches.items()
                                    for field, value in zip(("dw", "db", "threshold"), patch)})
    return choices, patches


def evaluate(c, x, choices, patches, out):
    val = np.flatnonzero(c["is_val"])
    labels = c["labels"][val]
    y = labels[:, TARGET]
    small = c["small"][val] & (y == 1)
    base = c["logits"][val].astype(np.float64)
    base_pos = base[:, TARGET] >= 0
    correct0 = base_pos == (y == 1)
    report, summary = {}, []
    all_f1 = [counts(labels[:, j], base[:, j] >= 0)["f1"] for j in range(20)]
    image_rows = [{"image_id": str(i), "label": int(t), "small": int(s)}
                  for i, t, s in zip(c["ids"][val], y, small)]
    for group, (dw, db, threshold) in patches.items():
        z = base[:, TARGET] + x[val] @ dw + db
        prob = expit(z)
        pos = prob >= threshold
        correct = pos == (y == 1)
        stats = score(y, z, threshold)
        stats.update({"macro_f1": (sum(all_f1) - all_f1[TARGET] + stats["f1"]) / 20,
                      "small_tp": int((small & pos).sum()), "small_positive_total": int(small.sum()),
                      "recovered_baseline_fn": int(((y == 1) & ~base_pos & pos).sum()),
                      "lost_baseline_tp": int(((y == 1) & base_pos & ~pos).sum()),
                      "new_fp": int(((y == -1) & ~base_pos & pos).sum()),
                      "corrected_baseline_fp": int(((y == -1) & base_pos & ~pos).sum()),
                      "threshold": threshold, "delta_norm": float(np.sqrt(dw @ dw + db * db))})
        report[group] = stats
        summary.append({"group": group, "method": METHODS[group], "rule": choices[group]["rule"],
                        "setting": choices[group]["setting"], **stats})
        for idx, row in enumerate(image_rows):
            change = "保持"
            if y[idx] == 0:
                change = "忽略"
            elif correct0[idx] != correct[idx]:
                change = "修复" if correct[idx] else "退化"
            row.update({group+"_prob": float(prob[idx]), group+"_pred": int(pos[idx]), group+"_change": change})
    save_csv(out / "summary.csv", summary)
    save_csv(out / "per_image.csv", image_rows)
    save_json(out / "metrics.json", {"groups": report, "selection": choices, "validation_images": len(val),
                                     "target_class": "pottedplant", "target_index": TARGET})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, programs = load_programs(args.candidates)
    c = load_cache(args.cache)
    x = c["X"].astype(np.float64)
    w, b = c["W"][TARGET].astype(np.float64), float(c["b"][TARGET])
    original = c["logits"][:, TARGET].astype(np.float64)
    args.out.mkdir(parents=True, exist_ok=True)
    choices, patches = select_edits(x, c["labels"][:, TARGET], original, c["small"], c["ids"],
                                    np.flatnonzero(~c["is_val"]), w, b, programs, args.out, manifest)
    print("Selected and saved patches using training folds only.", flush=True)
    result = evaluate(c, x, choices, patches, args.out)
    print(json.dumps({g: {k: s[k] for k in ("ap", "f1", "tp", "fn", "fp")} for g, s in result.items()}), flush=True)


if __name__ == "__main__":
    main()
