"""Reproduce the INIT-KD baseline, tune on development, and verify one export."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "course"))
VENDOR = HERE.parents[1] / "tmp" / "clean_plant3_local_replay" / "vendor"
if VENDOR.is_dir():
    sys.path.append(str(VENDOR))

import numpy as np
import torch
import torch.nn.functional as F
import timm
import torchvision

from backbone import build_backbone
from data import VOCMultiTask, collate
from metrics import confusion_matrix, detection_map, macro_f1
from model import MultiTaskModel
import overall_rules as rules
from voc_heads import MultiTaskHeads, VOC_CLASSES
from voc_heads.assignment import STRIDES as COURSE_STRIDES
from voc_heads.detection import LevelOutput
from optimization import (
    BIAS_KEY, SCALE_KEY, STRIDES, SCALE_DELTA, RECIPE, EDITS, FIXED, JOINTS, Joint,
    choose_on_development, edited_state, effective_joint_digest, meets_release_gate, replay_distances, score_joint,
)


MODEL_SHA = "0c862ded42ce784d9c39a45614ff69e6920bdae96f0f52335b4a2f925fd4f1dd"
RULES_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
METRICS_SHA = "bf89c71789c258ea1b55f9c3e3950d048ca36608137674ad875fb3c0880d2f79"
WEIGHT_MEMBER = "weights/INIT-KD_ep29.pth"
BATCH_SIZE = 4
SCORE_NAMES = ("f1", "mAP50", "mIoU", "mean")
BASE = (EDITS[0], FIXED)
BASE_NATIVE = (EDITS[0], None)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def joint_hash(rule):
    return effective_joint_digest(rule, RULES_SHA, digest(HERE / "optimization.py"))


def write_json(path, content):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def read_original(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        payload = io.BytesIO(archive.read(WEIGHT_MEMBER))
    if hashlib.sha256(payload.getbuffer()).hexdigest() != MODEL_SHA:
        raise ValueError("The INIT-KD archive does not contain the verified epoch-29 weights")
    accepted = {"numpy.core.multiarray.scalar", "numpy.dtype"}
    if not set(torch.serialization.get_unsafe_globals_in_checkpoint(payload)).issubset(accepted):
        raise ValueError("Unexpected checkpoint metadata types")
    payload.seek(0)
    allow = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allow += [type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64, np.uint64, np.bool_)]
    with torch.serialization.safe_globals(allow):
        checkpoint = torch.load(payload, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 28:
        raise ValueError("The checkpoint is not the selected epoch-29 model")
    return checkpoint


def load_model(state):
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(state, strict=True)
    return model.float().eval().cuda()


def read_npz(path):
    with np.load(path, allow_pickle=False) as files:
        return dict(files)


def check_prediction_manifest(root):
    manifest = root / "SHA256SUMS"
    checked = set()
    for row in manifest.read_text(encoding="utf-8-sig").splitlines():
        expected, relative = row.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or path in checked or digest(path) != expected:
            raise ValueError(f"Prediction archive integrity check failed for {relative}")
        checked.add(path)
    if len(checked) != 1264:
        raise ValueError("Unexpected number of files in the prediction manifest")
    return {"files": len(checked), "sha256": digest(manifest)}


def load_inputs(root, prediction_dir):
    ids = (prediction_dir / "ids.txt").read_text(encoding="utf-8-sig").split()
    manifest = json.loads((prediction_dir / "split_validation.json").read_text(encoding="utf-8"))
    if len(ids) != 315 or len(set(ids)) != 315 or ids != manifest["validation"]:
        raise ValueError("The predictions and validation manifest must contain the same 315 IDs in order")
    historical = root / "课程原图方法消融实验" / "含检测尺度的扩展消融" / "output" / "protocol.json"
    split = json.loads(historical.read_text(encoding="utf-8-sig"))
    dev, hold = set(split["dev_ids"]), set(split["hold_ids"])
    if len(dev) != 157 or len(hold) != 158 or dev & hold or dev | hold != set(ids):
        raise ValueError("The historical development and holdout sets do not match these 315 IDs")
    if tuple(split["scale_delta"]) != SCALE_DELTA or split["scale_parameter"] != SCALE_KEY:
        raise ValueError("The verified historical FCOS change differs from the planned delta")
    truth = {image_id: read_npz(prediction_dir / "ground_truth_npz" / f"{image_id}.npz") for image_id in ids}
    original = {image_id: read_npz(prediction_dir / "predictions_npz" / f"{image_id}.npz") for image_id in ids}
    return ids, dev, hold, truth, original, manifest["sha256"]


def joint_result(item, seg_sample, geo, rule):
    context = rules.prepare(item, seg_sample, geo)
    present, scores = score_joint(context, rule, rules.PLANT)
    return {
        **item, "class_present": present, "scores": scores,
        "mask": rules.apply_seg(context, RECIPE["seg"]),
    }


@torch.inference_mode()
def predict_modes(model, images, geometry, rule=FIXED, precision="fp32"):
    """Run the student once and return both original and joint predictions."""
    images = images.to(next(model.parameters()).device, dtype=torch.float32)
    with torch.autocast(images.device.type, enabled=precision == "bf16", dtype=torch.bfloat16):
        outputs = model(images, geometry)
    native = model.heads.predict(outputs, geometry, class_threshold=0.5, score_threshold=0.05, nms_iou=0.6)
    joint = [
        joint_result(item, seg, geo, rule)
        for item, seg, geo in zip(native, outputs["segmentation"], geometry, strict=True)
    ]
    return native, joint


@dataclass
class RawBatch:
    ids: tuple
    geometry: tuple
    cls: torch.Tensor
    levels: tuple
    raw_boxes: tuple
    segmentation: dict


@contextmanager
def temporary_edit(model, edit):
    state = model.state_dict()
    updated = edited_state(state, edit)
    changed = {k: state[k].clone() for k in (BIAS_KEY, SCALE_KEY) if state[k] is not updated[k]}
    try:
        for key in changed:
            state[key].copy_(updated[key])
        yield
    finally:
        for key, original in changed.items():
            state[key].copy_(original)


@torch.inference_mode()
def capture_batch(model, images, geometry, ids):
    raw_boxes, seg_inputs = [], []
    classifier = model.heads.segmentation.classifier
    det_handle = model.heads.detection.regressor.register_forward_hook(
        lambda module, inputs, output: raw_boxes.append(output)
    )
    seg_handle = classifier.register_forward_pre_hook(lambda module, inputs: seg_inputs.append(inputs[0]))
    try:
        outputs = model(images, geometry)
    finally:
        seg_handle.remove()
        det_handle.remove()
    if len(raw_boxes) != len(STRIDES) or len(seg_inputs) != 1:
        raise RuntimeError("Unexpected FCOS pyramid or segmentation classifier invocation count")
    new_bias = classifier.bias.detach().clone()
    new_bias[0] -= 1.0
    changed_seg = F.conv2d(
        seg_inputs[0], classifier.weight, new_bias, classifier.stride,
        classifier.padding, classifier.dilation, classifier.groups,
    )
    return RawBatch(
        tuple(ids), tuple(geometry), outputs["classification"].cpu(),
        tuple(LevelOutput(*(t.cpu() for t in level)) for level in outputs["detection"]),
        tuple(t.cpu() for t in raw_boxes),
        {0.0: outputs["segmentation"].cpu(), -1.0: changed_seg.cpu()},
    )


def replay_heads(model, raw, selected_ids, edits):
    indices = [i for i, image_id in enumerate(raw.ids) if image_id in selected_ids]
    ids = [raw.ids[i] for i in indices]
    if not ids:
        return {}
    geo = [raw.geometry[i] for i in indices]
    take = lambda tensor: tensor[indices].cuda()
    probabilities, present = model.heads.classification.predict(take(raw.cls), threshold=0.5)
    original = [LevelOutput(*(take(t) for t in level)) for level in raw.levels]
    detections = {}
    for changed in dict.fromkeys(edit.scales for edit in edits):
        levels = original
        if changed:
            scales = model.heads.detection.scales
            scaled = scales + scales.new_tensor(SCALE_DELTA)
            distances = replay_distances([take(t) for t in raw.raw_boxes], scaled)
            levels = [level._replace(distances=d) for level, d in zip(original, distances, strict=True)]
        detections[changed] = model.heads.detection.predict(levels, geo, score_threshold=0.05, nms_iou=0.6)
    segmentation = {}
    for delta in dict.fromkeys(edit.background_delta for edit in edits):
        logits = take(raw.segmentation[delta])
        segmentation[delta] = (logits, model.heads.segmentation.predict(logits, geo))
    replay = {}
    for edit in edits:
        logits, masks = segmentation[edit.background_delta]
        native = [
            {"class_probabilities": p, "class_present": decision, "mask": mask, **box}
            for p, decision, mask, box in zip(probabilities, present, masks, detections[edit.scales], strict=True)
        ]
        replay[edit] = list(zip(ids, native, logits, geo, strict=True))
    return replay


def compare_predictions(left, right):
    for actual, expected in zip(left, right, strict=True):
        for key in ("class_present", "mask", "labels"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(actual["boxes"], expected["boxes"], rtol=0, atol=0.001)
        torch.testing.assert_close(actual["scores"], expected["scores"], rtol=0, atol=0.000002)


@torch.inference_mode()
def check_physical_replay(model, raw, images):
    replay = replay_heads(model, raw, set(raw.ids), EDITS)
    for edit, records in replay.items():
        replay_native = [item for _, item, _, _ in records]
        replay_joint = [joint_result(item, seg, geo, FIXED) for _, item, seg, geo in records]
        with temporary_edit(model, edit):
            actual_native, actual_joint = predict_modes(model, images, raw.geometry)
        compare_predictions(replay_native, actual_native)
        compare_predictions(replay_joint, actual_joint)
        if edit == EDITS[0]:
            locked = [rules.apply_selected(item, seg, geo, RECIPE) for _, item, seg, geo in records]
            compare_predictions(replay_joint, locked)


def batches(dataset):
    for start in range(0, len(dataset), BATCH_SIZE):
        images, _, geometry, rows = collate(
            [dataset[i] for i in range(start, min(start + BATCH_SIZE, len(dataset)))]
        )
        yield images.cuda(), geometry, [row["image_id"] for row in rows]


def cpu_record(predicted):
    return {name: predicted[name].cpu().numpy() for name in ("class_present", "boxes", "labels", "scores", "mask")}


@torch.inference_mode()
def evaluate_replay(model, raw_batches, ids, candidates):
    parameters = defaultdict(list)
    for edit, rule in candidates:
        parameters[edit].append(rule)
    selected = set(ids)
    results = {candidate: {} for candidate in candidates}
    for raw in raw_batches:
        for edit, images in replay_heads(model, raw, selected, parameters).items():
            for image_id, item, seg, geo in images:
                plain = cpu_record(item)
                context = None
                joint_mask = None
                for rule in parameters[edit]:
                    output = plain
                    if rule is not None:
                        if context is None:
                            context = rules.prepare(item, seg, geo)
                            joint_mask = rules.apply_seg(context, RECIPE["seg"]).cpu().numpy()
                        present, scores = score_joint(context, rule, rules.PLANT)
                        output = {**plain, "class_present": present.cpu().numpy(),
                                  "scores": scores.cpu().numpy(), "mask": joint_mask}
                    results[edit, rule][image_id] = output
    if any(list(records) != ids for records in results.values()):
        raise RuntimeError("Predictions diverged from the fixed evaluation IDs and order")
    return results


def summarize(pred, truth, ids, seg=None):
    p = [pred[image_id] for image_id in ids]
    g = [truth[image_id] for image_id in ids]
    f1 = macro_f1(np.stack([row["class_present"] for row in p]), np.stack([row["class_labels"] for row in g]))
    ap, per_ap = detection_map(p, g)
    if seg is None:
        matrix = confusion_matrix([row["mask"] for row in p], [row["mask"] for row in g])
        correct = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - correct
        per_iou = [float(tp / u) if u else None for tp, u in zip(correct, union, strict=True)]
        seg = (float(np.mean([value for value in per_iou if value is not None])), per_iou)
    miou, per_iou = seg
    return {"f1": f1, "mAP50": ap, "mIoU": miou, "mean": (f1 + ap + miou) / 3,
            "per_class_ap": dict(zip(VOC_CLASSES, per_ap, strict=True)),
            "per_class_iou": dict(zip(("background", *VOC_CLASSES), per_iou, strict=True))}


def summarize_grid(predictions, truth, ids):
    seg = {}
    scores = {}
    for (edit, rule), rows in predictions.items():
        group = (edit, rule is None)
        value = summarize(rows, truth, ids, seg.get(group))
        seg[group] = (value["mIoU"], list(value["per_class_iou"].values()))
        scores[edit, rule] = value
    return scores


def promotions(native, joint, truth, ids):
    before = np.stack([native[i]["class_present"] for i in ids]) >= .5
    after = np.stack([joint[i]["class_present"] for i in ids]) >= .5
    labels = np.stack([truth[i]["class_labels"] for i in ids])
    added = after & ~before
    return {
        key: dict(total=int(counts.sum()), by_class=dict(zip(VOC_CLASSES, counts.tolist(), strict=True)))
        for key, counts in {
            "true_positives": (added & (labels == 1)).sum(0),
            "false_positives": (added & (labels == -1)).sum(0),
            "difficult": (added & (labels == 0)).sum(0),
        }.items()
    }


def archived_context(row):
    item = {key: torch.from_numpy(row[key]) for key in ("boxes", "labels", "scores", "mask")}
    item["class_probabilities"] = torch.from_numpy(row["class_present"])
    return rules.prepare(item, None, None)


@torch.inference_mode()
def archived_checks(archived_predictions, truth, ids, reference):
    native = summarize(archived_predictions, truth, ids)
    for metric in SCORE_NAMES:
        if abs(native[metric] - reference["native"][metric]) > 1e-10:
            raise RuntimeError(f"Archived native predictions do not match checkpoint {metric}")
    cls, det = [], []
    for i in ids:
        row = archived_predictions[i]
        context = archived_context(row)
        cls.append(rules.apply_cls(context, RECIPE["cls"]).numpy())
        det.append({**row, "scores": rules.apply_det(context, RECIPE["det"]).numpy()})
    joint = {
        "f1": macro_f1(np.stack(cls), np.stack([truth[i]["class_labels"] for i in ids])),
        "mAP50": detection_map(det, [truth[i] for i in ids])[0],
    }
    for metric, score in joint.items():
        if abs(score - reference["joint"][metric]) > 1e-10:
            raise RuntimeError(f"Locked joint rules do not reproduce the archived {metric}")
    return {"native": native, "joint_cls_and_det": joint}


def scores_only(row):
    return {name: float(row[name]) for name in SCORE_NAMES}


def key_for(candidate):
    edit, rule = candidate
    return f"{edit.name}/{rule.name if rule is not None else 'native'}"


def row_for(candidate, score):
    edit, rule = candidate
    return {"weight": edit.name, "recipe": rule.name if rule is not None else "native", **score}


def write_scores(path, dev, hold, full):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(("split", "weight", "recipe", "Macro-F1_pct", "mAP50_pct", "mIoU_pct", "score_pct"))
        for subset, scores in (("dev", dev), ("hold", hold), ("full", full)):
            for candidate, score in scores.items():
                weight, recipe = key_for(candidate).split("/", 1)
                csv_writer.writerow((subset, weight, recipe, *(f"{score[name] * 100:.8f}" for name in SCORE_NAMES)))


def environment():
    return {
        "python": sys.version.split()[0], "python_executable": sys.executable,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "timm": timm.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "numpy": np.__version__,
        "precision": "FP32", "tf32": False, "canvas": 512, "batch": BATCH_SIZE,
    }


def make_dataset(root, ids):
    return VOCMultiTask(root / "VOCdataset", ids, False, canvas=512)


def write_prediction_archive(path, predictions, truth, ids):
    # Save the two audited sets and their ground truth together for independent rescoring.
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("ids.txt", "\n".join(ids) + "\n")
        for field, records in {**predictions, "ground_truth": truth}.items():
            for i in ids:
                record = io.BytesIO()
                np.savez(record, **records[i])
                archive.writestr(f"{field}/{i}.npz", record.getvalue())


def select_and_export(args, ids, dev, hold, truth, original, split_sha, checkpoint):
    archive_reference = {mode: scores_only(checkpoint["metrics"][mode]) for mode in ("native", "joint")}
    archive_proof = archived_checks(original, truth, ids, archive_reference)
    model = load_model(checkpoint["model"])
    cache = []
    start = time.monotonic()
    for images, geo, batch_ids in batches(make_dataset(args.course_root, ids)):
        raw = capture_batch(model, images, geo, batch_ids)
        if not cache:
            check_physical_replay(model, raw, images)
            print("4-image physical edit and locked-rule parity verified", flush=True)
        cache.append(raw)
    print(f"Captured 315 images with one backbone pass each in {time.monotonic()-start:.1f} s", flush=True)

    base_rows = evaluate_replay(model, cache, ids, [BASE_NATIVE, BASE])
    base_summary = summarize_grid(base_rows, truth, ids)
    baseline_diff = {
        name: {key: (base_summary[candidate][key] - archive_reference[name][key]) * 100 for key in SCORE_NAMES}
        for name, candidate in (("native", BASE_NATIVE), ("joint", BASE))
    }
    if max(abs(x) for mode in baseline_diff.values() for x in mode.values()) > .15:
        raise RuntimeError(f"Local baseline difference is too large for portable comparison: {baseline_diff}")
    print("Local baseline", scores_only(base_summary[BASE_NATIVE]), scores_only(base_summary[BASE]), flush=True)

    dev_ids = [i for i in ids if i in dev]
    hold_ids = [i for i in ids if i in hold]
    candidates = [(edit, mode) for edit in EDITS for mode in (None, *JOINTS)]
    dev_predictions = evaluate_replay(model, cache, dev_ids, candidates)
    development = summarize_grid(dev_predictions, truth, dev_ids)
    chosen = choose_on_development({k: v["mean"] for k, v in development.items() if k[1] is not None})
    native_chosen = (chosen[0], None)
    print("Locked on development", key_for(chosen), development[chosen]["mean"], flush=True)
    write_json(HERE / "development_selection.json", {
        "dev_ids": dev_ids, "hold_ids": hold_ids, "chosen": key_for(chosen), "edit": asdict(chosen[0]),
        "joint": asdict(chosen[1]), "candidate_count": len(candidates),
        "selection_score": development[chosen]["mean"],
        "baseline_score": development[BASE]["mean"],
    })

    shortlisted = list(dict.fromkeys((BASE_NATIVE, BASE, native_chosen, chosen)))
    hold_candidates = [k for k in shortlisted if k not in base_rows]
    hold_predictions = evaluate_replay(model, cache, hold_ids, hold_candidates)
    full_rows = {}
    for k in shortlisted:
        rows = base_rows.get(k)
        if rows is None:
            merged = dev_predictions[k] | hold_predictions[k]
            rows = {image_id: merged[image_id] for image_id in ids}
        full_rows[k] = rows
        hold_predictions[k] = {image_id: rows[image_id] for image_id in hold_ids}
    hold_scores = summarize_grid(hold_predictions, truth, hold_ids)
    full_scores = summarize_grid(full_rows, truth, ids)
    release = chosen != BASE and meets_release_gate(
        hold_scores[chosen]["mean"], hold_scores[BASE]["mean"],
        full_scores[chosen]["mean"], base_summary[BASE]["mean"], archive_reference["joint"]["mean"],
    )
    export = None
    if release:
        output = HERE / "INIT-KD_ep29_optimized.pth"
        partial = output.with_suffix(".pth.partial")
        torch.save(
            {"model": edited_state(checkpoint["model"], chosen[0]), "epoch": checkpoint["epoch"],
             "parent_sha256": MODEL_SHA, "joint_recipe": RECIPE, "joint_thresholds": asdict(chosen[1]),
             "weight_edit": asdict(chosen[0]), "rules_sha256": RULES_SHA,
             "joint_effective_sha256": joint_hash(chosen[1])},
            partial,
        )
        partial.replace(output)
        export = {"path": output.name, "sha256": digest(output)}
        write_json(HERE / "joint_config.json", {
            "recipe": RECIPE, "thresholds": asdict(chosen[1]), "rules_source_sha256": RULES_SHA,
            "effective_sha256": joint_hash(chosen[1]),
        })
    write_scores(HERE / "scores.csv", development, hold_scores, full_scores)
    report = {
        "environment": environment(),
        "archive": {"weight_sha256": MODEL_SHA, "split_hash_in_manifest": split_sha,
                    "metrics_sha256": METRICS_SHA, "rules_sha256": RULES_SHA,
                    "reference": archive_reference, "recomputed": archive_proof},
        "archive_difference_pp": baseline_diff,
        "physical_parity_images": list(cache[0].ids),
        "historical_fcos_delta": dict(zip(STRIDES, SCALE_DELTA, strict=True)),
        "eval_ids": ids, "dev_ids": dev_ids, "hold_ids": hold_ids,
        "development": [row_for(k, score) for k, score in development.items()],
        "holdout": [row_for(k, score) for k, score in hold_scores.items()],
        "full": [row_for(k, score) for k, score in full_scores.items()],
        "chosen": key_for(chosen), "edit": asdict(chosen[0]), "joint_thresholds": asdict(chosen[1]),
        "released": release, "export": export,
        "classification_additions": {
            phase: {
                "baseline": promotions(base_rows[BASE_NATIVE], base_rows[BASE], truth, group),
                "selected": promotions(full_rows[native_chosen], full_rows[chosen], truth, group),
            }
            for phase, group in (("dev", dev_ids), ("hold", hold_ids), ("full", ids))
        },
    }
    write_json(HERE / "results.json", report)
    print("Holdout", hold_scores[chosen]["mean"], "baseline", hold_scores[BASE]["mean"], flush=True)
    print("Full", full_scores[chosen]["mean"], "baseline", base_summary[BASE]["mean"], "released", release, flush=True)


@torch.inference_mode()
def direct_evaluation(model, dataset, ids, truth, rule, precision):
    native, joint = {}, {}
    for images, geo, batch_ids in batches(dataset):
        n, j = predict_modes(model, images, geo, rule, precision)
        native.update((i, cpu_record(x)) for i, x in zip(batch_ids, n, strict=True))
        joint.update((i, cpu_record(x)) for i, x in zip(batch_ids, j, strict=True))
    if list(native) != ids or list(joint) != ids:
        raise RuntimeError("Physical verification produced the wrong evaluation ID order")
    return {"native": native, "joint": joint}


def load_submission(path):
    """Load an optimized physical student and its embedded joint parameters."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    rule = Joint(**saved["joint_thresholds"])
    if saved["joint_recipe"] != RECIPE or saved["joint_effective_sha256"] != joint_hash(rule):
        raise ValueError("Submission rule parameters do not match the inference code")
    return load_model(saved["model"]), rule, saved


@torch.inference_mode()
def archived_class_check(original, truth, result, rule):
    # Each unchanged task reads the native heads, so the exact full-score change
    # is the change in classification Macro-F1 divided by three.
    if result["edit"] != asdict(EDITS[0]) or rule.floor != FIXED.floor:
        return None
    before, after = {}, {}
    for i, row in original.items():
        context = archived_context(row)
        before[i] = score_joint(context, FIXED, rules.PLANT)[0].numpy()
        after[i] = score_joint(context, rule, rules.PLANT)[0].numpy()
    report = {}
    for name, ids in (("dev", result["dev_ids"]), ("hold", result["hold_ids"]), ("full", result["eval_ids"])):
        base, tuned, labels = (np.stack([items[i] for i in ids]) for items in (before, after, {
            i: truth[i]["class_labels"] for i in ids
        }))
        old, new = macro_f1(base, labels), macro_f1(tuned, labels)
        report[name] = {
            "f1_baseline": old, "f1_candidate": new, "composite_delta_pp": (new - old) * 100 / 3,
            "changed_decisions": int(np.count_nonzero(base != tuned)),
            "removed_false_positives": int(np.count_nonzero(base & ~tuned & (labels == -1))),
            "removed_true_positives": int(np.count_nonzero(base & ~tuned & (labels == 1))),
        }
    original_joint = result["archive"]["reference"]["joint"]
    if abs(report["full"]["f1_baseline"] - original_joint["f1"]) > 1e-10:
        raise RuntimeError("Archived classification rules disagree with archived metrics")
    report["full"]["baseline"] = original_joint["mean"]
    report["full"]["candidate"] = original_joint["mean"] + report["full"]["composite_delta_pp"] / 100
    return report


@torch.inference_mode()
def verify_export(args, ids, truth, original, checkpoint):
    result = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    if result["eval_ids"] != ids:
        raise ValueError("Verification uses a different image roster")
    edit = next(entry for entry in EDITS if asdict(entry) == result["edit"])
    rule = Joint(**result["joint_thresholds"])
    baseline_model = load_model(checkpoint["model"])
    ds = make_dataset(args.course_root, ids)
    baseline = direct_evaluation(baseline_model, ds, ids, truth, FIXED, "fp32")
    if result["released"]:
        exported = HERE / result["export"]["path"]
        if digest(exported) != result["export"]["sha256"]:
            raise ValueError("Exported weight digest changed")
        selected_model, saved_rule, saved = load_submission(exported)
        if saved["parent_sha256"] != MODEL_SHA or saved_rule != rule:
            raise ValueError("Exported weights or configuration do not match the selected candidate")
        state = saved["model"]
        expected = edited_state(checkpoint["model"], edit)
        if state.keys() != expected.keys() or any(not torch.equal(state[k], expected[k]) for k in expected):
            raise ValueError("Exported state differs from the planned physical weight edit")
        selected = direct_evaluation(selected_model, ds, ids, truth, rule, "fp32")
    else:
        selected_model = baseline_model
        if (edit, rule) == BASE:
            selected = baseline
        else:
            with temporary_edit(baseline_model, edit):
                selected = direct_evaluation(baseline_model, ds, ids, truth, rule, "fp32")
    physical_scores = {}
    for scope, scope_ids in (("holdout", result["hold_ids"]), ("full", ids)):
        lookup = {(row["weight"], row["recipe"]): row for row in result[scope]}
        physical_scores[scope] = {}
        for label, rows, specification in (("baseline", baseline, BASE), ("locked", selected, (edit, rule))):
            branch, params = specification
            physical_scores[scope][label] = {}
            for mode, recipe in (("native", "native"), ("joint", params.name)):
                score = summarize(rows[mode], truth, scope_ids)
                expected = lookup[branch.name, recipe]
                if any(f"{score[k]:.4f}" != f"{expected[k]:.4f}" for k in SCORE_NAMES):
                    raise RuntimeError(f"Physical {scope} {label} {mode} does not match replay: {scores_only(score)}")
                physical_scores[scope][label][mode] = score
    hold = physical_scores["holdout"]
    full = physical_scores["full"]
    release = (edit, rule) != BASE and meets_release_gate(
        hold["locked"]["joint"]["mean"], hold["baseline"]["joint"]["mean"],
        full["locked"]["joint"]["mean"], full["baseline"]["joint"]["mean"],
        result["archive"]["reference"]["joint"]["mean"],
    )
    if release != result["released"]:
        raise RuntimeError("Physical verification disagrees with the release decision")
    active = "locked" if release else "baseline"
    name = "verified_predictions.zip"
    write_prediction_archive(HERE / name, selected if release else baseline, truth, ids)
    proof = {
        "released": release, "images": len(ids),
        "weight_sha256": result["export"]["sha256"] if release else MODEL_SHA,
        "precision": "FP32", "strict_reload": True, "scores": full[active],
        "physical_scores": physical_scores, "holdout_gate_recomputed": True,
        "joint_effective_sha256": {"baseline": joint_hash(FIXED), "locked": joint_hash(rule)},
        "archive_class_only_check": archived_class_check(original, truth, result, rule),
        "server_prediction_manifest": check_prediction_manifest(args.predictions),
        "prediction_archive": {"path": name, "sha256": digest(HERE / name)},
    }
    if args.check_bf16 and release:
        base = direct_evaluation(baseline_model, ds, ids, truth, FIXED, "bf16")
        candidate = direct_evaluation(selected_model, ds, ids, truth, rule, "bf16")
        proof["bf16_sensitivity"] = {
            "baseline": {mode: scores_only(summarize(rows, truth, ids)) for mode, rows in base.items()},
            "frozen_candidate": {mode: scores_only(summarize(rows, truth, ids)) for mode, rows in candidate.items()},
        }
    write_json(HERE / "verification.json", proof)
    print("Independent strict reload verified", {k: scores_only(v) for k, v in full[active].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Reload and score the resulting physical model")
    parser.add_argument("--check-bf16", action="store_true", help="Check precision sensitivity after selection")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("Run from the CUDA-capable local environment")
    if COURSE_STRIDES != STRIDES or digest(Path(rules.__file__)) != RULES_SHA or digest(HERE / "course" / "metrics.py") != METRICS_SHA:
        raise RuntimeError("The fixed decoding, scoring, or rule source changed")
    data = load_inputs(args.course_root, args.predictions)
    checkpoint = read_original(args.weights)
    if args.verify:
        verify_export(args, data[0], data[3], data[4], checkpoint)
    else:
        select_and_export(args, *data, checkpoint)


if __name__ == "__main__":
    main()
