"""Pair IK29 and earlier models on the same small ground-truth boxes."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
sys.path.insert(0, str(OUTPUTS / "IK29_验证集薄弱项诊断"))
from diagnose import load_verified
from run import FIXED, digest, direct_evaluation, load_model, make_dataset
from metrics import box_iou, detection_map
from voc_heads import ImageGeometry, VOC_CLASSES

T4 = OUTPUTS / "检测教师蒸馏" / "CloudStudio_T4"
LEDGER = T4 / "YOLO26l检测特征蒸馏" / "run" / "score"
MODES = ("native", "joint")
KEYS = ("boxes", "labels", "scores")
E21_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
PACKED_SHA = "1dc6c9b07a2784fcdf3f0bc6e7292ef8e107f06bf06ad711bd3534408cd36ed8"
ARCHIVES = {
    "A0": "A0_base",
    "E21-纯真值续训": "E21_GT_s42",
    "E21-检测特征蒸馏": "E21_FKD_s42",
    "A0-纯真值续训": "A0_GT_s42",
    "A0-检测特征蒸馏": "A0_FKD_s42",
}


def load_weights(path, member, expected_sha):
    with zipfile.ZipFile(path) as archive:
        payload = io.BytesIO(archive.read(member))
    if hashlib.sha256(payload.getbuffer()).hexdigest() != expected_sha:
        raise ValueError(f"{path.name}: checkpoint member SHA-256 mismatch")
    unsafe = set(torch.serialization.get_unsafe_globals_in_checkpoint(payload))
    if not unsafe.issubset({"numpy.core.multiarray.scalar", "numpy.dtype"}):
        raise ValueError(f"{path.name}: unexpected archived metadata types")
    payload.seek(0)
    allow = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allow += [type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64, np.uint64, np.bool_)]
    with torch.serialization.safe_globals(allow):
        return torch.load(payload, map_location="cpu", weights_only=True)["model"]


def get_archive(name, ids, ground_truth):
    path = LEDGER / f"{name}.jsonl.gz"
    proof = json.loads((LEDGER / f"{name}.json").read_text(encoding="utf-8"))
    if digest(path) != proof["ledger_sha256"]:
        raise ValueError(f"{name}: ledger SHA-256 mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    ledger = {row["id"]: row for row in rows}
    if len(rows) != len(ids) or set(ledger) != set(ids):
        raise ValueError(f"{name}: validation IDs differ")
    results = {mode: {} for mode in MODES}
    for image_id, gt in zip(ids, ground_truth, strict=True):
        item = ledger[image_id]
        if (not np.array_equal(item["gt"]["labels"], gt["labels"])
                or not np.allclose(gt["boxes"], np.asarray(item["gt"]["boxes"]).reshape(-1, 4), atol=1e-4, rtol=0)
                or tuple(item["size"]) != gt["mask"].shape):
            raise ValueError(f"{name}/{image_id}: GT dimensions, labels or boxes differ from IK29")
        for mode in MODES:
            row = item["pred"]
            box = np.asarray(row["boxes"], dtype=np.float32).reshape(-1, 4)
            labels = np.asarray(row["labels"], dtype=np.int64)
            scores = np.asarray(row["scores"] if mode == "joint" else item["native_scores"], dtype=np.float32)
            if not (len(box) == len(labels) == len(scores)):
                raise ValueError(f"{name}/{image_id}: native/joint boxes or scores are misaligned")
            results[mode][image_id] = {"boxes": box, "labels": labels, "scores": scores}
    return results, {"kind": "T4 FP32 prediction ledger", "checkpoint_sha256": proof["checkpoint_sha256"],
                     "ledger_sha256": proof["ledger_sha256"], "source": str(path)}


def flags_for(gt):
    height, width = gt["mask"].shape
    resize = ImageGeometry.letterbox((height, width))
    rh, rw = resize.resized_size
    area = (gt["boxes"][:, 2:] - gt["boxes"][:, :2]).prod(1)
    canvas_area = area * (rh / height) * (rw / width)
    return canvas_area < 32**2, area / (height * width) < .01, canvas_area


def matched(pred, gt, overlaps, minimum_score):
    result = np.full(len(gt["labels"]), -1, dtype=int)
    for index in np.argsort(-pred["scores"], kind="stable"):
        if pred["scores"][index] < minimum_score:
            break
        candidates = np.flatnonzero(gt["labels"] == pred["labels"][index])
        if len(candidates):
            best = candidates[np.argmax(overlaps[index, candidates])]
            if overlaps[index, best] >= .50 and result[best] < 0:
                result[best] = index
    return result


def measure(rows, ids, truth):
    events = {}
    for image_id, gt in zip(ids, truth, strict=True):
        p = rows[image_id]
        overlaps = box_iou(p["boxes"], gt["boxes"])
        hit50 = matched(p, gt, overlaps, .50)
        hit25 = matched(p, gt, overlaps, .25)
        for j, label in enumerate(gt["labels"]):
            same = p["labels"] == label
            qualified = same & (overlaps[:, j] >= .50)
            events[image_id, j] = {
                "hit50": bool(hit50[j] >= 0), "hit25": bool(hit25[j] >= 0),
                "candidate": bool(qualified.any()),
                "best_same_class_iou": float(overlaps[same, j].max()) if same.any() else None,
                "best_qualified_score": float(p["scores"][qualified].max()) if qualified.any() else None,
            }
    return events


def read_historical_matches(path, variants, ids, truth, a0):
    gt = dict(zip(ids, truth, strict=True))
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 676:
        raise ValueError(f"{path.name}: wrong GT box count")
    results = {name: {mode: {} for mode in MODES} for name in variants}
    seen = set()
    for row in rows:
        image_id = row["image_id"]
        index = int(row["gt_index"])
        key = (image_id, index)
        target = gt[image_id]
        if (key in seen or VOC_CLASSES[target["labels"][index]-1] != row["class_name"]
                or not np.allclose(json.loads(row["gt_box"]), target["boxes"][index], atol=1e-4, rtol=0)
                or bool(int(row["tiny"])) != flags_for(target)[1][index]):
            raise ValueError(f"{path.name}: GT identity mismatch at {key}")
        seen.add(key)
        for mode in MODES:
            if bool(int(row[f"A0_base_{mode}_hit"])) != a0[mode][key]["hit50"]:
                raise ValueError(f"{path.name}: fixed score matcher disagrees with A0 ledger at {key}")
            for name, prefix in variants.items():
                results[name][mode][key] = {
                    "hit50": bool(int(row[f"{prefix}_{mode}_hit"])), "hit25": None,
                    "candidate": None, "best_same_class_iou": None, "best_qualified_score": None,
                }
    return results


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(events, selections):
    metrics = {}
    for subset, keys in selections.items():
        metrics[subset] = {"boxes": len(keys)}
        for field in ("hit50", "hit25", "candidate"):
            values = [events[k][field] for k in keys]
            metrics[subset][field] = sum(values) if all(v is not None for v in values) else None
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, required=True)
    args = parser.parse_args()
    ids, native, joint, truth, proof = load_verified()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models, sources, ap50 = {}, {}, {}

    def add(name, predictions, provenance):
        models[name] = {m: measure(predictions[m], ids, truth) for m in MODES}
        ap50[name] = {m: detection_map([predictions[m][i] for i in ids], truth)[0] * 100 for m in MODES}
        sources[name] = provenance

    add("IK29", dict(native=dict(zip(ids, native, strict=True)), joint=dict(zip(ids, joint, strict=True))),
        {"kind": "local FP32 verified predictions", "checkpoint_sha256": proof["weight_sha256"],
         "prediction_archive_sha256": proof["prediction_archive"]["sha256"]})
    for label, archive, member, expected in (
        ("E21", "weights.zip", "weights/best_epoch21_model.pth", E21_SHA),
        ("历史打包版", "最优模型权重_第21轮_综合85.4258.zip", "epoch21_best_joint.pth", PACKED_SHA),
    ):
        model = load_model(load_weights(args.course_root / archive, member, expected))
        outputs = direct_evaluation(model, make_dataset(args.course_root, ids), ids, truth, rule=FIXED, precision="fp32")
        add(label, outputs, {"kind": "local FP32 rerun", "checkpoint_sha256": expected,
                              "archive": archive, "member": member})
        del model, outputs
        torch.cuda.empty_cache()
        print(f"{label} scored on {len(ids)} verified frames", flush=True)

    for label, name in ARCHIVES.items():
        predictions, provenance = get_archive(name, ids, truth)
        add(label, predictions, provenance)
    e21_archive, e21_source = get_archive("raw_base", ids, truth)
    e21_archived_matches = {mode: measure(e21_archive[mode], ids, truth) for mode in MODES}
    for directory, name, variants in (
        ("YOLO26l教师蒸馏", "yolo26_kd_instances.csv",
         {"A0-输出蒸馏": "A0_yolo_kd", "A0-输出蒸馏的真值对照": "A0_truth"}),
        ("YOLO26l全目标骨干蒸馏", "full_kd_instances.csv",
         {"A0-全目标骨干蒸馏": "A0_c3_full_yolo", "A0-全目标蒸馏的真值对照": "A0_c3_truth"}),
    ):
        path = T4 / directory / name
        models.update(read_historical_matches(path, variants, ids, truth, models["A0"]))
        for label in variants:
            sources[label] = {"kind": "T4 FP32 matched-instance ledger at score 0.50",
                              "source": str(path), "sha256": digest(path)}
            ap50[label] = {m: None for m in MODES}

    selections = {"small_512": [], "tiny_original_1pct": [], "all": []}
    box_info = {}
    for image_id, gt in zip(ids, truth, strict=True):
        small, tiny, area = flags_for(gt)
        for j, label in enumerate(gt["labels"]):
            key = image_id, j
            selections["all"].append(key)
            if small[j]:
                selections["small_512"].append(key)
            if tiny[j]:
                selections["tiny_original_1pct"].append(key)
            box_info[key] = {"class": VOC_CLASSES[label - 1], "small_512": bool(small[j]),
                             "tiny_original_1pct": bool(tiny[j]), "canvas_area": float(area[j])}
    if [len(selections[k]) for k in ("small_512", "tiny_original_1pct", "all")] != [33, 53, 676]:
        raise ValueError(f"Unexpected size bins: { {k: len(v) for k, v in selections.items()} }")

    summary, details, paired, overview = [], [], {}, {}
    for name, modes in models.items():
        overview[name], paired[name] = {}, {}
        for mode, events in modes.items():
            measured = summarize(events, selections)
            overview[name][mode] = measured
            for subset, fields in measured.items():
                summary.append({"model": name, "mode": mode, "subset": subset, **fields,
                                "full_ap50_pct": ap50[name][mode]})
            for key, fields in box_info.items():
                if fields["small_512"] or fields["tiny_original_1pct"]:
                    details.append({"model": name, "mode": mode, "image_id": key[0], "gt_index": key[1],
                                    **fields, **events[key]})
            if name != "IK29":
                reference = models["IK29"][mode]
                paired[name][mode] = {
                    subset: {
                        "ik29_gained": [k for k in keys if reference[k]["hit50"] and not events[k]["hit50"]],
                        "ik29_lost": [k for k in keys if not reference[k]["hit50"] and events[k]["hit50"]],
                    }
                    for subset, keys in selections.items() if subset != "all"
                }
    if overview["IK29"]["joint"]["small_512"]["hit50"] != 4 or overview["IK29"]["joint"]["small_512"]["candidate"] != 14:
        raise ValueError("IK29 counts diverge from the earlier validation audit")

    class_rows = []
    for name, modes in models.items():
        for mode, events in modes.items():
            for subset, keys in selections.items():
                if subset == "all":
                    continue
                classes = sorted({box_info[k]["class"] for k in keys})
                for category in classes:
                    same = [k for k in keys if box_info[k]["class"] == category]
                    class_rows.append({"model": name, "mode": mode, "subset": subset, "class": category,
                                       **summarize(events, {subset: same})[subset]})
    write_rows(HERE / "小目标汇总.csv", summary)
    write_rows(HERE / "逐框配对明细.csv", details)
    write_rows(HERE / "小目标逐类对比.csv", class_rows)
    report = {
        "validation_images": len(ids), "gt_boxes": len(box_info), "iou": .50, "score_cutoffs": [.25, .50],
        "small_and_tiny_overlap": len(set(selections["small_512"]) & set(selections["tiny_original_1pct"])),
        "sources": sources, "summary": overview, "full_ap50_pct": ap50, "paired_ik29": paired,
        "e21_archive_check": {
            "source": e21_source,
            "summary": {mode: summarize(rows, selections) for mode, rows in e21_archived_matches.items()},
            "hit_differences": {
                mode: sum(e21_archived_matches[mode][key]["hit50"] != models["E21"][mode][key]["hit50"] for key in box_info)
                for mode in MODES
            },
        },
    }
    (HERE / "对比证据.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, modes in overview.items():
        print(name, "AP50", ap50[name]["joint"], "native", modes["native"]["small_512"],
              "joint", modes["joint"]["small_512"], "joint historical tiny", modes["joint"]["tiny_original_1pct"]["hit50"])


if __name__ == "__main__":
    main()
