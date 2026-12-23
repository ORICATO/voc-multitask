"""Fit IK29 background and FCOS offsets on development images, with frozen holdout."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "INIT-KD_ep29_提交分优化"
sys.path.insert(0, str(PRIOR))
from run import (FIXED, MODEL_SHA, RULES_SHA, batches, digest, direct_evaluation, load_inputs,
                 load_model, make_dataset, read_original, scores_only, summarize, write_json,
                 write_prediction_archive)
from optimization import RECIPE, SCALE_DELTA, replay_distances
from metrics import macro_f1
import overall_rules as rules
from voc_heads.detection import LevelOutput
from sweep_core import BIAS_KEY, SCALE_KEY, ZERO, apply_parameters, background_mask, prepare_ranked_ap, ranked_ap

BIAS_GRID = (-1., -.75, -.5, -.375, -.25, -.1875, -.125, -.09375, -.0625, -.03125,
             0., .03125, .0625, .09375, .125, .1875, .25)
SCALE_AXES = ((-.04, -.02, .02, .04),) * 4 + ((-.02, .02),)
FINE_STEPS = (.01, .005)
LIMIT = .06
SCORE_NAMES = ("f1", "mAP50", "mIoU", "mean")
BASE = (0., ZERO)


@dataclass
class Frame:
    image_id: str
    geometry: object
    probabilities: torch.Tensor
    foreground: torch.Tensor
    backgrounds: dict
    masks: dict
    valid: np.ndarray
    true_indices: np.ndarray


@dataclass
class Capture:
    frames: list
    levels: tuple
    regressor: tuple


@torch.inference_mode()
def build_cache(model, dataset, selected_ids, truth):
    classifier = model.heads.segmentation.classifier
    kept = []
    for images, geometry, ids in batches(dataset):
        indices = [i for i, image_id in enumerate(ids) if image_id in selected_ids]
        if not indices:
            continue
        regressions, seg_input = [], []
        h_reg = model.heads.detection.regressor.register_forward_hook(
            lambda module, inputs, output: regressions.append(output)
        )
        h_seg = classifier.register_forward_pre_hook(lambda module, inputs: seg_input.append(inputs[0]))
        try:
            outputs = model(images, geometry)
        finally:
            h_reg.remove()
            h_seg.remove()
        if len(regressions) != 5 or len(seg_input) != 1:
            raise RuntimeError("Unexpected IK29 head structure")
        segmentation = outputs["segmentation"]
        bg = {0.: segmentation[:, 0:1]}
        for delta in BIAS_GRID:
            if delta:
                bias = classifier.bias.detach().clone()
                bias[0] += delta
                updated = F.conv2d(seg_input[0], classifier.weight, bias, classifier.stride,
                                   classifier.padding, classifier.dilation, classifier.groups)
                bg[delta] = updated[:, 0:1].contiguous()
        probabilities = model.heads.classification.predict(outputs["classification"], threshold=.5)[0]
        frames = []
        for i in indices:
            geo = geometry[i]
            restored = rules._restored(segmentation[i], geo)
            foreground = restored[1:].contiguous()
            fg_value, name = foreground.max(0)
            label = name + 1
            backgrounds = {
                delta: restored[0].clone() if delta == 0 else rules._restored(x[i], geo)[0]
                for delta, x in bg.items()
            }
            masks = {delta: background_mask(y, fg_value, label) for delta, y in backgrounds.items()}
            if not torch.equal(masks[0.], restored.argmax(0).to(torch.uint8)):
                raise RuntimeError("Background split does not match the original segmentation head")
            target = truth[ids[i]]["mask"].ravel()
            valid = target != 255
            frames.append(Frame(ids[i], geo, probabilities[i], foreground, backgrounds, masks,
                                valid, target[valid].astype(np.int64) * 21))
        kept.append(Capture(
            frames,
            tuple(LevelOutput(*(t[indices] for t in level)) for level in outputs["detection"]),
            tuple(raw[indices] for raw in regressions),
        ))
    if {r.image_id for batch in kept for r in batch.frames} != set(selected_ids):
        raise RuntimeError("Development prediction cache has the wrong roster")
    return kept


def mean_iou_from_confusion(confusion):
    positives = confusion.diagonal()
    union = confusion.sum(0) + confusion.sum(1) - positives
    valid = union > 0
    return float((positives[valid] / union[valid]).mean())


class Sweep:
    def __init__(self, model, cache, truth):
        self.detector = model.heads.detection
        self.base_scales = self.detector.scales
        self.cache = cache
        self.truth = [truth[frame.image_id] for batch in cache for frame in batch.frames]
        self.class_labels = np.stack([r["class_labels"] for r in self.truth])
        self.rows = {}

    @torch.inference_mode()
    def evaluate(self, scale_delta, biases, stage):
        missing = [b for b in dict.fromkeys(biases) if (b, scale_delta) not in self.rows]
        if not missing:
            return
        start = time.monotonic()
        scales = self.base_scales + self.base_scales.new_tensor(scale_delta)
        if not bool(torch.isfinite(scales).all() and (scales > 0).all()):
            raise ValueError(f"Invalid candidate scales {scale_delta}")
        retained = []
        scores = {b: [] for b in missing}
        decisions = {b: [] for b in missing}
        confusion = {b: np.zeros(441, dtype=np.int64) for b in missing}
        for batch in self.cache:
            if scale_delta == ZERO:
                levels = batch.levels
            else:
                new_distances = replay_distances(batch.regressor, scales)
                levels = [old._replace(distances=d) for old, d in zip(batch.levels, new_distances, strict=True)]
            boxes = self.detector.predict(levels, [frame.geometry for frame in batch.frames],
                                          score_threshold=.05, nms_iou=.6)
            for frame, box in zip(batch.frames, boxes, strict=True):
                retained.append({k: box[k].cpu().numpy() for k in ("boxes", "labels")})
                base = {**box, "class_probabilities": frame.probabilities, "mask": frame.masks[0.]}
                context = rules.prepare(base, frame.foreground, frame.geometry)
                scores_fg = frame.foreground - .75 * context.image_penalty[:, None, None]
                scores_fg += .8 * context.box_boost[1:]
                value, order = scores_fg.max(0)
                label = order + 1
                for bias in missing:
                    c = context if bias == 0 else rules.prepare(
                        {**base, "mask": frame.masks[bias]}, frame.foreground, frame.geometry
                    )
                    decisions[bias].append(rules.apply_cls(c, RECIPE["cls"]).cpu().numpy())
                    scores[bias].append(rules.apply_det(c, RECIPE["det"]).cpu().numpy())
                    mask = background_mask(frame.backgrounds[bias], value, label).cpu().numpy().ravel()
                    pixels = frame.true_indices + mask[frame.valid]
                    confusion[bias] += np.bincount(pixels, minlength=441)
        ranking = prepare_ranked_ap(retained, self.truth)
        for bias in missing:
            f1 = macro_f1(np.stack(decisions[bias]), self.class_labels)
            ap50 = ranked_ap(ranking, scores[bias])
            miou = mean_iou_from_confusion(confusion[bias].reshape(21, 21))
            self.rows[bias, scale_delta] = {
                "stage": stage, "bias_delta": bias, "scale_delta": list(scale_delta),
                "f1": f1, "mAP50": ap50, "mIoU": miou, "mean": (f1 + ap50 + miou) / 3,
            }
        print(f"{stage} {scale_delta} | {len(missing)} new trials | "
              f"best {100*self.rows[self.best()]['mean']:.6f} | {time.monotonic()-start:.1f}s", flush=True)

    def best(self, adjusted_only=False):
        def rank(k):
            bias, delta = k
            changes = int(bias != 0) + sum(x != 0 for x in delta)
            return (-self.rows[k]["mean"], changes, abs(bias) + sum(map(abs, delta)), k)

        return min((k for k in self.rows if not adjusted_only or k != BASE), key=rank)


def axis_at(vector, index, value):
    return vector[:index] + (round(value, 6),) + vector[index + 1:]


def sweep_search(sweep):
    sweep.evaluate(ZERO, BIAS_GRID, "background_grid")
    seed_bias = sweep.best()[0]
    screening_biases = (0., seed_bias)
    preferred = []
    for k, options in enumerate(SCALE_AXES):
        choices = [axis_at(ZERO, k, shift) for shift in options]
        for scales in choices:
            sweep.evaluate(scales, screening_biases, f"screen_P{k + 3}")
        best_axis = max([ZERO, *choices], key=lambda s: sweep.rows[seed_bias, s]["mean"])
        preferred.append(best_axis[k])
    sweep.evaluate(tuple(preferred), screening_biases, "combine_best_axes")
    sweep.evaluate(SCALE_DELTA, (-1., 0., seed_bias), "historical_control")
    for step in FINE_STEPS:
        for k in range(5):
            bias, center = sweep.best()
            for target in dict.fromkeys((center[k] - step, center[k] + step, 0.)):
                if abs(target) <= LIMIT:
                    sweep.evaluate(axis_at(center, k, target), (bias,), f"refine_{step:.3f}_P{k+3}")
    best_scales = sweep.best()[1]
    sweep.evaluate(best_scales, BIAS_GRID, "background_recheck")


def save_search_log(rows):
    path = HERE / "开发集搜索.csv"
    partial = path.with_suffix(".csv.partial")
    with partial.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("stage", "background_delta", "P3_delta", "P4_delta", "P5_delta", "P6_delta", "P7_delta",
                         "Macro-F1_pct", "mAP50_pct", "mIoU_pct", "composite_pct"))
        for row in sorted(rows.values(), key=lambda item: -item["mean"]):
            writer.writerow((row["stage"], row["bias_delta"], *row["scale_delta"],
                             *(100 * row[k] for k in SCORE_NAMES)))
    partial.replace(path)


def score_physical(model, dataset, ids, truth, splits):
    rows = direct_evaluation(model, dataset, ids, truth, FIXED, "fp32")
    return {
        split: {mode: summarize(output, truth, group) for mode, output in rows.items()}
        for split, group in splits.items()
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if digest(Path(rules.__file__)) != RULES_SHA:
        raise ValueError("The fixed combined inference rules changed")
    ids, dev, hold, truth, _, split_sha = load_inputs(args.course_root, args.predictions)
    checkpoint = read_original(args.weights)
    splits = {
        "development": [i for i in ids if i in dev],
        "holdout": [i for i in ids if i in hold],
        "full": ids,
    }
    dataset = make_dataset(args.course_root, ids)
    model = load_model(checkpoint["model"])
    cache = build_cache(model, dataset, dev, truth)
    print(f"Cached {len(dev)} development images, CUDA cached allocation "
          f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    sweep = Sweep(model, cache, truth)
    sweep.evaluate(ZERO, (0.,), "baseline_verification")
    old = json.loads((PRIOR / "results.json").read_text(encoding="utf-8"))
    reference = next(x for x in old["development"] if x["weight"] == "original" and x["recipe"] == "fixed")
    for metric in SCORE_NAMES:
        if abs(sweep.rows[BASE][metric] - reference[metric]) > 1e-8:
            raise RuntimeError(f"Cached development baseline differs from prior {metric}: "
                               f"{sweep.rows[BASE][metric]} vs {reference[metric]}")
    print("Fixed-rule baseline reproduced on development before searching", flush=True)
    sweep_search(sweep)
    selected = sweep.best(adjusted_only=True)
    save_search_log(sweep.rows)
    locked = {
        "searched_combinations": len(sweep.rows), "development_ids": splits["development"],
        "holdout_ids": splits["holdout"], "baseline": sweep.rows[BASE], "selected": sweep.rows[selected],
        "bias_grid": BIAS_GRID, "scale_axes": SCALE_AXES, "fine_steps": FINE_STEPS,
    }
    write_json(HERE / "开发集锁定.json", locked)
    print("Locked best adjusted parameters", selected, scores_only(sweep.rows[selected]), flush=True)
    del sweep, cache
    torch.cuda.empty_cache()

    baseline, _ = score_physical(model, dataset, ids, truth, splits)
    del model
    changed = apply_parameters(checkpoint["model"], *selected)
    stored = HERE / "IK29_背景与尺度候选.pth.partial"
    torch.save({
        "model": changed, "epoch": checkpoint["epoch"], "parent_sha256": MODEL_SHA,
        "joint_recipe": RECIPE, "rules_sha256": RULES_SHA, "bias_delta": selected[0],
        "scale_delta": list(selected[1]),
    }, stored)
    reloaded = torch.load(stored, map_location="cpu", weights_only=True)
    if reloaded["model"].keys() != changed.keys() or any(
        not torch.equal(reloaded["model"][key], tensor) for key, tensor in changed.items()
    ):
        raise RuntimeError("Reloaded physical parameters differ from the selected state")
    candidate, predictions = score_physical(load_model(reloaded["model"]), dataset, ids, truth, splits)
    full_reference = next(x for x in old["full"] if x["weight"] == "original" and x["recipe"] == "fixed")
    for metric in SCORE_NAMES:
        if abs(candidate["development"]["joint"][metric] - locked["selected"][metric]) > 1e-8:
            raise RuntimeError(f"Physically reloaded candidate differs from the development sweep on {metric}: "
                               f"{candidate['development']['joint'][metric]} vs {locked['selected'][metric]}")
        if abs(baseline["full"]["joint"][metric] - full_reference[metric]) > 1e-8:
            raise RuntimeError(f"Physical full baseline does not match the previous fixed-rule reference on {metric}")

    archive_score = float(checkpoint["metrics"]["joint"]["mean"])
    change = {split: {
        mode: {k: (candidate[split][mode][k] - baseline[split][mode][k]) * 100 for k in SCORE_NAMES}
        for mode in ("native", "joint")} for split in splits}
    release = (change["development"]["joint"]["mean"] > 0 and change["holdout"]["joint"]["mean"] > 0
               and candidate["full"]["joint"]["mean"] > max(baseline["full"]["joint"]["mean"], archive_score))
    exported = None
    if release:
        path = HERE / "IK29_背景与尺度优化.pth"
        stored.replace(path)
        exported = {"path": path.name, "sha256": digest(path)}
        write_prediction_archive(HERE / "优化权重复评逐图预测.zip", predictions, truth, ids)
    else:
        stored.unlink()
    result = {
        "selection": locked, "model_sha256": MODEL_SHA, "validation_hash": split_sha,
        "rules_sha256": RULES_SHA, "cuda": torch.version.cuda, "torch": torch.__version__,
        "physical_reload": True, "baseline": baseline, "candidate": candidate, "deltas_pp": change,
        "archived_joint_mean": archive_score, "released": release, "export": exported,
        "before": {"background_bias": float(checkpoint["model"][BIAS_KEY][0]),
                   "fcos_scales": checkpoint["model"][SCALE_KEY].tolist()},
        "after": {"background_bias": float(changed[BIAS_KEY][0]), "fcos_scales": changed[SCALE_KEY].tolist()},
    }
    write_json(HERE / "结果证据.json", result)
    print("Physical joint scores", {k: (100*baseline[k]["joint"]["mean"], 100*candidate[k]["joint"]["mean"])
                                     for k in splits}, "released", release, flush=True)


if __name__ == "__main__":
    main()
