"""Reproduce the course scorer and compare matched YOLO26 feature-distillation arms."""

import gzip
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np


METRICS = ("macro_f1", "map50", "miou", "mean")
MODES = ("native", "joint")
LABELS = {
    "mean": "综合分增量",
    "map50": "检测 mAP50 增量",
    "macro_f1": "分类退化上限",
    "miou": "分割退化上限",
    "tiny_hits": "极小框退化上限",
    "net_fp": "总误报增量上限",
}
HISTORICAL = {"packaged": 85.4258, "output_kd": 85.707235}
THRESHOLDS = {
    "mean_pp_min": 0.10,
    "map50_pp_strictly_greater_than": 0.0,
    "macro_f1_pp_min": -0.20,
    "miou_pp_min": -0.20,
    "tiny_hits_min": -1,
    "net_fp_max": 3,
}


def _legacy():
    full = Path(os.environ.get("VOC_FULL_KD_CODE", Path(__file__).resolve().parents[1] / "yolo26_full_kd"))
    if str(full) not in sys.path:
        sys.path.append(str(full))
    import report_full_kd
    import run_wsp

    return report_full_kd, run_wsp


def _arm_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(f"Invalid evaluation arm name {name!r}")
    return name


def score_one(model, ds, cfg, ids, name, root, *, checkpoint_sha256):
    """Run one student forward per original view and retain native and joint evidence."""
    import torch

    legacy, course = _legacy()
    score = legacy.score
    name = _arm_name(name)
    if not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256 or ""):
        raise ValueError("Missing or invalid checkpoint SHA-256")
    if name in score.BASE_SHA and score.BASE_SHA[name] != checkpoint_sha256:
        raise ValueError(f"{name}: wrong starting checkpoint")
    root = Path(root)
    dest = root / "score"
    dest.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    lookup = {iid: i for i, iid in enumerate(ds.ids)}
    score.check(len(ids) == len(set(ids)) == 315 and score.id_sha(ids) == score.IDS_SHA
                and set(ids) <= lookup.keys(), "Incorrect ordered course validation IDs")
    score.check(not model.training and not ds.train and ds.canvas == 512 and ds.with_original
                and all(p.dtype == torch.float32 for p in model.parameters()), "Expected native FP32 evaluation")
    score.check([cfg[k] for k in ("class_threshold", "score_threshold", "nms_iou")] == [.5, .05, .6],
                "Different inference thresholds")
    receipt = dest / (name + ".json")
    ledger = dest / (name + ".jsonl.gz")
    if receipt.is_file() and ledger.is_file():
        existing = json.loads(receipt.read_bytes())
        score.check(existing.get("checkpoint_sha256") == checkpoint_sha256, f"Existing score for different {name} weights")
        prior, rows = legacy.head_only.read_arm(root, name, course)
        legacy.head_only.verify_metrics(legacy.native_metrics(course, rows), prior["native"], name + ".native")
        return prior

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    device = next(model.parameters()).device
    print("SCORE_START", name, flush=True)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, len(ids), 6):
            batch = [ds[lookup[i]] for i in ids[start:start + 6]]
            geometry = [sample["geometry"] for sample in batch]
            x = torch.stack([sample["image"] for sample in batch]).to(device=device, dtype=torch.float32)
            outputs = model(x, geometry)
            raw = model.heads.predict(outputs, geometry, class_threshold=.5, score_threshold=.05, nms_iou=.6)
            for i, (sample, geo, pred) in enumerate(zip(batch, geometry, raw, strict=True)):
                native = course.row_record(sample, pred)
                joint = course.apply_selected(pred, outputs["segmentation"][i], geo, course.RULE)
                score.check(torch.equal(pred["boxes"], joint["boxes"]) and torch.equal(pred["labels"], joint["labels"]),
                            "Joint readout changed detection box correspondence")
                row = course.row_record(sample, joint)
                row.update(size=list(sample["original_size"]), native_scores=native["pred"]["scores"],
                           native_tasks={key: native[key] for key in legacy.NATIVE_FIELDS})
                rows.append(row)
    score.check([r["id"] for r in rows] == ids, "Model output order differs from validation order")
    result = score.describe(course, rows)
    result["native"] = legacy.native_metrics(course, rows)
    score.verify_base(name, result)
    legacy.head_only.verify_metrics(result["native"]["map50"], result["detection"]["native"]["map50"], "native AP50")
    temporary = ledger.with_suffix(".partial")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(ledger)
    result.update(name=name, images=len(rows), image_forwards=len(rows), batch=6, precision="FP32", view="original",
                  ids_sha256=score.IDS_SHA, checkpoint_sha256=checkpoint_sha256, ledger_sha256=score.file_sha(ledger))
    score.json_write(receipt, result)
    print("SCORE_DONE", name, result["joint"]["mean"], flush=True)
    return result


def _ranks(records):
    """Keep the original image order and within-image detection order for tied scores."""
    records.sort(key=lambda hit: -hit[0])
    groups = []
    for score, image, hit in records:
        if groups and groups[-1][:2] == (score, image):
            groups[-1][2].append(hit)
        else:
            groups.append((score, image, [hit]))
    return groups


def _ap(weights, positives, groups):
    if not groups:
        return np.zeros(len(weights), dtype=float)
    image_indices, hit_flags, duplicate_ordinals, multiplicities = [], [], [], []
    for _, image, hits in groups:
        if len(set(hits)) == 1:
            image_indices.append(image)
            hit_flags.append(hits[0])
            duplicate_ordinals.append(0)
            multiplicities.append(len(hits))
        else:
            # A repeated image contributes its whole TP/FP sequence in each tied block.
            for occurrence in range(1, int(weights[:, image].max()) + 1):
                image_indices.extend([image] * len(hits))
                hit_flags.extend(hits)
                duplicate_ordinals.extend([occurrence] * len(hits))
                multiplicities.extend([1] * len(hits))
    count = weights[:, image_indices]
    ordinal = np.asarray(duplicate_ordinals)
    count = np.where(ordinal > 0, count >= ordinal, count * multiplicities)
    tp = count * hit_flags
    precision = np.cumsum(tp, axis=1) / np.maximum(1, np.cumsum(count, axis=1))
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    return (envelope * tp).sum(axis=1) / np.maximum(positives, 1)


class RankedEvaluation:
    """Sufficient per-image statistics for exact re-evaluation under resampling."""

    def __init__(self, rows, mode, box_iou):
        n = len(rows)
        self.gt = np.zeros((n, 20), dtype=np.int64)
        self.cls = np.zeros((n, 2, 20), dtype=np.int64)
        self.seg = np.zeros((n, 2, 21), dtype=np.int64)
        records = [[] for _ in range(20)]
        for k, row in enumerate(rows):
            task = row if mode == "joint" else row["native_tasks"]
            true_cls = np.asarray(row["y"])
            predicted_cls = np.asarray(task["cls"], dtype=bool)
            self.cls[k, 0] = 2 * (predicted_cls & (true_cls == 1))
            self.cls[k, 1] = (predicted_cls & (true_cls != 0)).astype(int) + (true_cls == 1)
            cm = np.zeros(441, dtype=np.int64)
            index, values = task["cm"]
            cm[index] = values
            cm = cm.reshape(21, 21)
            self.seg[k, 0] = cm.diagonal()
            self.seg[k, 1] = cm.sum(axis=0) + cm.sum(axis=1) - cm.diagonal()

            gt = row["gt"]
            prediction = row["pred"]
            gt_labels = np.asarray(gt["labels"], dtype=np.intp)
            gt_boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
            boxes = np.asarray(prediction["boxes"]).reshape(-1, 4)
            labels = np.asarray(prediction["labels"], dtype=np.intp)
            scores = np.asarray(prediction["scores"] if mode == "joint" else row["native_scores"])
            self.gt[k] = np.bincount(gt_labels, minlength=21)[1:]
            for label in np.unique(labels):
                selected = np.flatnonzero(labels == label)
                selected = selected[np.argsort(-scores[selected], kind="stable")]
                overlaps = box_iou(boxes[selected], gt_boxes[gt_labels == label])
                used = np.zeros(overlaps.shape[1], dtype=bool)
                for j, points in zip(selected, overlaps, strict=True):
                    hit = 0
                    if len(points):
                        best = int(np.argmax(points))
                        if points[best] >= .50 and not used[best]:
                            hit = 1
                            used[best] = True
                    records[label - 1].append((float(scores[j]), k, hit))
        self.records = [_ranks(record) for record in records]

    def score(self, weights):
        count, n = weights.shape
        positives = weights @ self.gt
        cls = (weights @ self.cls.reshape(n, -1)).reshape(count, 2, 20)
        f1 = (cls[:, 0] / np.maximum(cls[:, 1], 1)).mean(axis=1)
        seg = (weights @ self.seg.reshape(n, -1)).reshape(count, 2, 21)
        valid = seg[:, 1] > 0
        mean_iou = (seg[:, 0] / np.maximum(seg[:, 1], 1)).sum(axis=1) / np.maximum(1, valid.sum(axis=1))
        mean_ap = sum(_ap(weights, positives[:, i], groups) for i, groups in enumerate(self.records)) / 20
        return 100 * np.column_stack((f1, mean_ap, mean_iou, (f1 + mean_ap + mean_iou) / 3))


def paired_bootstrap(gt_rows, fkd_rows, gt_metrics, fkd_metrics, box_iou, *, repeats=2000):
    ids = [r["id"] for r in gt_rows]
    if ids != [r["id"] for r in fkd_rows] or len(ids) != len(set(ids)) or not ids or repeats <= 0:
        raise ValueError("Bootstrap requires paired unique image IDs and a positive replicate count")
    n = len(ids)
    seed = 20261207
    result = {"replicates": repeats, "seed": seed, "images": n, "unit": "paired image", "confidence": 0.95}
    for mode in MODES:
        before = RankedEvaluation(gt_rows, mode, box_iou)
        after = RankedEvaluation(fkd_rows, mode, box_iou)
        observed = np.asarray([[m[mode][k] for k in METRICS] for m in (gt_metrics, fkd_metrics)])
        ones = np.ones((1, n), dtype=np.int64)
        np.testing.assert_allclose(np.concatenate((before.score(ones), after.score(ones))), observed, rtol=0, atol=1e-8)
        rng = np.random.default_rng(seed)
        deltas = []
        for start in range(0, repeats, 64):
            size = min(64, repeats - start)
            draws = rng.integers(n, size=(size, n))
            weights = np.stack([np.bincount(draw, minlength=n) for draw in draws])
            deltas.append(after.score(weights) - before.score(weights))
        low, high = np.quantile(np.concatenate(deltas), [.025, .975], axis=0)
        result[mode] = {k: {"low": float(lo), "high": float(hi)}
                        for k, lo, hi in zip(METRICS, low, high, strict=True)}
    return result


def _deltas(after, before, mode):
    return {k: after[mode][k] - before[mode][k] for k in METRICS}


def acceptance(fkd, gt, base):
    change = _deltas(fkd, gt, "joint")
    detection = {key: fkd["detection"]["joint"][key] - gt["detection"]["joint"][key]
                 for key in ("tiny_hits", "FP")}
    tolerance = 1e-10
    checks = {
        "mean": change["mean"] >= THRESHOLDS["mean_pp_min"] - tolerance,
        "map50": change["map50"] > THRESHOLDS["map50_pp_strictly_greater_than"],
        "macro_f1": change["macro_f1"] >= THRESHOLDS["macro_f1_pp_min"] - tolerance,
        "miou": change["miou"] >= THRESHOLDS["miou_pp_min"] - tolerance,
        "tiny_hits": detection["tiny_hits"] >= THRESHOLDS["tiny_hits_min"],
        "net_fp": detection["FP"] <= THRESHOLDS["net_fp_max"],
    }
    passes = all(checks.values())
    return {
        "passes": passes,
        "candidate": passes and fkd["joint"]["mean"] > base["joint"]["mean"],
        "checks": checks,
        "observed": {"joint_delta_pp": change, "tiny_hits_delta": detection["tiny_hits"], "net_fp": detection["FP"]},
    }


def compare(root, base_name, gt_name, fkd_name, *, repeats=2000):
    legacy, course = _legacy()
    score = legacy.score
    root = Path(root)
    names = [_arm_name(name) for name in (base_name, gt_name, fkd_name)]
    if len(set(names)) != len(names) or repeats < 0:
        raise ValueError("Expected distinct baseline, GT and FKD names and a nonnegative bootstrap count")
    measurements, rows = {}, {}
    for name in names:
        measured, ledger = legacy.head_only.read_arm(root, name, course)
        legacy.head_only.verify_metrics(legacy.native_metrics(course, ledger), measured["native"], name + ".native")
        if name in score.BASE_SHA:
            score.check(measured["checkpoint_sha256"] == score.BASE_SHA[name], f"{name}: wrong starting checkpoint")
        measurements[name] = measured
        rows[name] = ledger
    base, gt, fkd = (measurements[name] for name in names)
    pairs = [(gt_name, base_name), (fkd_name, base_name), (fkd_name, gt_name)]
    folder = root / "comparisons" / fkd_name
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        paired = score.paired_artifacts(stage, rows, pairs)
        legacy.head_only.checked_pairs(pairs, paired, measurements)
        for after, before in pairs:
            paired[f"{after}_vs_{before}"]["native_delta_pp"] = _deltas(measurements[after], measurements[before], "native")
        if repeats:
            interval = paired_bootstrap(rows[gt_name], rows[fkd_name], gt, fkd, course.box_iou, repeats=repeats)
        else:
            interval = None
        result = {
            "base": base_name, "gt": gt_name, "fkd": fkd_name,
            "images": 315, "thresholds": THRESHOLDS, "bootstrap": interval,
            "arms": measurements, "paired": paired, **acceptance(fkd, gt, base),
            "historical_joint_mean": HISTORICAL,
            "fkd_minus_historical_pp": {k: fkd["joint"]["mean"] - v for k, v in HISTORICAL.items()},
            "instances_sha256": score.file_sha(stage / "selective_instances.csv"),
            "fp_sha256": score.file_sha(stage / "selective_fp.csv"),
        }
        score.json_write(stage / "summary.json", result)
        for src, dst in (("selective_instances.csv", "instances.csv"), ("selective_fp.csv", "false_positives.csv"),
                         ("summary.json", "summary.json")):
            (stage / src).replace(folder / dst)
    return result


def _rounds(comparison, metadata):
    epochs = comparison.get("epochs")
    if epochs is None:
        match = re.search(r"_e(\d+)$", comparison["fkd"])
        epochs = int(match[1]) if match else metadata.get("epochs")
    return epochs


def _verdict(comparison, repeats, metadata):
    epochs = _rounds(comparison, metadata)
    planned = comparison.get("planned_epochs", metadata.get("planned_epochs"))
    if epochs is not None and planned is not None and epochs < planned:
        return "阶段性结果"
    if not comparison["passes"]:
        return "未通过门槛"
    if not comparison["candidate"]:
        return "优于纯真值续训，低于或等于冻结起点"
    match = re.search(r"_s(42|43)(?:_e\d+)?$", comparison["fkd"])
    if match is not None:
        peer_seed = "43" if match[1] == "42" else "42"
        peer = repeats.get((comparison["base"], peer_seed, epochs))
        if peer and peer["passes"]:
            seed_42 = comparison if match[1] == "42" else peer
            interval = seed_42.get("bootstrap")
            if interval and interval["joint"]["mean"]["low"] > 0:
                return "稳定提升，可列为替换候选"
    return "课程验证集初步收益，可列为替换候选"


def write_report(root, comparisons, metadata):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    comparisons = list(comparisons.values()) if isinstance(comparisons, dict) else list(comparisons)
    by_seed = {}
    for comp in comparisons:
        m = re.search(r"_s(42|43)(?:_e\d+)?$", comp["fkd"])
        if m is not None:
            by_seed[(comp["base"], m[1], _rounds(comp, metadata))] = comp

    lines = ["# YOLO26l 检测特征蒸馏实验", "",
             "以下结果使用课程 315 张验证原图。每个学生对每张图做一次 512 输入的 FP32 前向，"
             "同时计算原生和联合推理评分。综合分为分类 Macro-F1、检测 mAP50、分割 mIoU 的等权平均。", ""]
    if not comparisons:
        lines += ["当前无同轮数、可评分的成对结果。", ""]
    else:
        lines += ["| 同起点配对 | 实际轮数 | 联合综合分增量 | 95% 配对区间 | 联合检测增量 | 极小框净增 | 总误报净增 | 判定 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for item in comparisons:
            observed = item["observed"]
            delta = observed["joint_delta_pp"]
            interval = item.get("bootstrap")
            if interval:
                limits = interval["joint"]["mean"]
                ci = f"[{limits['low']:+.4f}, {limits['high']:+.4f}]"
            else:
                ci = "未计算"
            lines.append(f"| {item['fkd']} − {item['gt']} | {_rounds(item, metadata) or '—'} "
                         f"| {delta['mean']:+.4f} | {ci} | {delta['map50']:+.4f} "
                         f"| {observed['tiny_hits_delta']:+d} | {observed['net_fp']:+d} "
                         f"| {_verdict(item, by_seed, metadata)} |")
        lines += ["", "| 模型 | 推理 | 分类 | 检测 | 分割 | 综合 | 极小框／53 | 重叠框／164 | 总误报 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        arms = {name: result for item in comparisons for name, result in item["arms"].items()}
        for name, arm in arms.items():
            for mode, title in (("native", "原生"), ("joint", "联合")):
                metrics = [f"{arm[mode][key]:.4f}" for key in METRICS]
                d = arm["detection"][mode]
                lines.append("| " + " | ".join([name, title, *metrics, str(d["tiny_hits"]), str(d["crowded_hits"]), str(d["FP"])]) + " |")
        lines.append("")
        for item in comparisons:
            paired = item["paired"][f"{item['fkd']}_vs_{item['gt']}"]
            fp = paired["joint"]["FP"]
            unmet = "、".join(LABELS[k] for k, ok in item["checks"].items() if not ok)
            old = item["fkd_minus_historical_pp"]["output_kd"]
            evidence = f"comparisons/{item['fkd']}"
            lines.append(f"- **{item['fkd']}** 的联合误报新增 {fp['added']} 个、消除 {fp['removed']} 个。"
                         f"相对历史输出蒸馏综合分变化 {old:+.4f} 个百分点。"
                         + (f"未达到{unmet}。 " if unmet else " ")
                         + f"[配对摘要]({evidence}/summary.json) · [误报明细]({evidence}/false_positives.csv)")
    lines += ["", "历史打包版综合分 85.4258，历史输出蒸馏综合分 85.7072。历史成绩沿用原实验配置。"
              "这些验证图参与过历史选参，区间描述同批课程验证图的配对变化。", ""]
    report = root / "实验结论.md"
    temporary = report.with_suffix(".partial")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report)
    return report
