"""Recompute the official-YOLO teacher's paired A0 student evaluation on all 315 course images."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve()
for directory in (Path(os.environ.get("VOC_PILOT", HERE.parents[1])),
                  Path(os.environ.get("VOC_SELECTIVE", HERE.parents[1] / "selective")),
                  Path(os.environ.get("WSP_BASE_CODE", HERE.parents[2] / "联合推理_骨干权重编辑"))):
    if directory.is_dir() and str(directory) not in sys.path:
        sys.path.append(str(directory))
import score as previous


GROUP = {"base": "A0_base", "truth": "A0_truth", "kd": "A0_yolo_kd"}
LABELS = {"A0_base": "A0 起点", "A0_truth": "纯真值", "A0_yolo_kd": "真值与 YOLO 教师蒸馏"}
ARCHIVE = {
    "summary_sha256": "e71ee004657c634106a417b79528d4bffeed73525b3db92837c58975910d88a2",
    "checkpoint_sha256": "bf94745ed06cb269acca93169e60e14994b579cb5139c32b631e90fb66ce0df6",
    "ledger_sha256": "fb76d840710462fe64f8dfdb87e2266bd650efd2c6940fce51521f93a51ec996",
    "joint": {"macro_f1": 92.43059048494956, "map50": 80.73925259161004,
              "miou": 83.49731342447869, "mean": 85.55571883367942},
    "detection": {"native": {"map50": 79.8077944778509, "TP": 494, "FP": 115, "FN": 182,
                             "tiny_hits": 13, "crowded_hits": 81},
                  "joint": {"map50": 80.73925259161004, "TP": 487, "FP": 92, "FN": 189,
                            "tiny_hits": 11, "crowded_hits": 81}},
}


def verify_metrics(a, b, field):
    if isinstance(a, dict):
        previous.check(isinstance(b, dict) and a.keys() == b.keys(), f"Different {field} metric fields")
        for key in a:
            verify_metrics(a[key], b[key], f"{field}.{key}")
    elif isinstance(a, list):
        previous.check(isinstance(b, list) and len(a) == len(b), f"Different {field} length")
        for index, value in enumerate(a):
            verify_metrics(value, b[index], f"{field}[{index}]")
    elif isinstance(a, float):
        previous.check(math.isclose(a, b, rel_tol=0., abs_tol=1.e-8), f"Recomputed {field}: {a} versus {b}")
    else:
        previous.check(a == b, f"Recomputed {field}: {a} versus {b}")


def read_arm(root, name, course):
    folder = root / "score"
    ledger = folder / (name + ".jsonl.gz")
    receipt = json.loads((folder / (name + ".json")).read_bytes())
    previous.check(receipt["name"] == name and receipt["images"] == receipt["image_forwards"] == 315
                   and receipt["batch"] == 6 and receipt["precision"] == "FP32" and receipt["view"] == "original"
                   and receipt["ids_sha256"] == previous.IDS_SHA and previous.file_sha(ledger) == receipt["ledger_sha256"]
                   and re.fullmatch(r"[a-f0-9]{64}", receipt["checkpoint_sha256"] or ""),
                   f"Invalid {name} score_one manifest")
    if name == GROUP["base"]:
        previous.check(receipt["checkpoint_sha256"] == previous.BASE_SHA[name], "Unexpected A0 starting checkpoint")
    with gzip.open(ledger, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    ids = [row["id"] for row in rows]
    previous.check(len(ids) == len(set(ids)) == 315 and previous.id_sha(ids) == previous.IDS_SHA,
                   f"Wrong course-validation IDs or order in {name}")
    for row in rows:
        pred = row["pred"]
        boxes = np.asarray(pred["boxes"]).reshape(-1, 4)
        sc = np.asarray([pred["scores"], row["native_scores"]])
        labels = np.asarray(pred["labels"], dtype=np.int64)
        previous.check(sc.shape == (2, len(boxes)) and labels.shape == (len(boxes),)
                       and np.isfinite(boxes).all() and (boxes[:, 2:] > boxes[:, :2]).all()
                       and np.isfinite(sc).all() and ((0 <= sc) & (sc <= 1)).all()
                       and ((1 <= labels) & (labels <= 20)).all(), f"Invalid detections in {name}/{row['id']}")
    independent = previous.describe(course, rows)
    for key in ("joint", "detection"):
        verify_metrics(independent[key], receipt[key], name + "." + key)
    previous.verify_base(name, receipt)
    return receipt, rows


def archive_comparison(truth):
    metrics = {k: truth["joint"][k] - v for k, v in ARCHIVE["joint"].items()}
    detection = {mode: {k: truth["detection"][mode][k] - v for k, v in ref.items()}
                 for mode, ref in ARCHIVE["detection"].items()}
    tolerance = .001
    counts_match = all(not v for mode in detection.values() for k, v in mode.items() if k != "map50")
    matches = counts_match and max(abs(x) for x in (*metrics.values(), *(m["map50"] for m in detection.values()))) <= tolerance
    return {"reference": ARCHIVE, "joint_delta_pp": metrics, "detection_delta": detection,
            "counts_match": counts_match, "metric_tolerance_pp": tolerance, "scores_reproduced": matches,
            "checkpoint_bytes_match": truth["checkpoint_sha256"] == ARCHIVE["checkpoint_sha256"],
            "ledger_bytes_match": truth["ledger_sha256"] == ARCHIVE["ledger_sha256"]}


def checked_pairs(pairs, updates, stats):
    for after, before in pairs:
        entry = updates[f"{after}_vs_{before}"]
        entry["joint_delta_pp"] = previous.deltas(stats[after], stats[before])
        for mode in ("native", "joint"):
            result = entry[mode]
            old, new = (stats[n]["detection"][mode] for n in (before, after))
            result["map50_delta_pp"] = new["map50"] - old["map50"]
            fp = result["FP"]
            previous.check(fp["retained"] + fp["added"] == new["FP"] and fp["retained"] + fp["removed"] == old["FP"],
                           f"Inconsistent {after}/{before} {mode} false-positive pairing")
            for subset, key in (("all", "TP"), ("tiny", "tiny_hits"), ("crowded", "crowded_hits")):
                gt = result["instances"][subset]
                previous.check(len(gt["gained"]) - len(gt["lost"]) == new[key] - old[key], "Inconsistent GT pairing")
            for cls, changes in result["by_class"].items():
                o, n = old["per_class"][cls], new["per_class"][cls]
                previous.check(changes["gained"] - changes["lost"] == n["TP"] - o["TP"]
                               and changes["fp_added"] - changes["fp_removed"] == n["FP"] - o["FP"],
                               f"Inconsistent {mode} class pairing for {cls}")
                changes["ap50_delta_pp"] = n["ap50"] - o["ap50"]


def render(summary):
    decision = summary["success"]["A0"]
    obs = decision["observed"]
    result = "通过" if summary["status"] == "pass" else "未通过"
    parts = ["# 官方 YOLO26l 教师蒸馏后的 A0 学生表现", "",
             f"蒸馏学生{result}预设验收。与同起点的纯真值训练相比，联合检测 mAP50 变化 "
             f"{obs['kd_minus_truth']['map50']:+.4f} 个百分点，综合分变化 {obs['kd_minus_truth']['mean']:+.4f} 个百分点。"
             f"极小框命中 {obs['tiny_hits']}/53，净变化 {obs['tiny_delta']:+d} 个，逐框对齐后新增误报 {obs['unmatched_new_fp']} 个。",
             "", "三组均在固定 315 张原图上以 512 输入、FP32 和批量 6 评估。每张图的一次学生前向同时提供原生和联合读数。"
             "联合综合分为分类 Macro-F1、检测 mAP50 和分割 mIoU 的百分制均值。", "",
             "| 学生版本 | 联合分类 | 联合检测 | 联合分割 | 综合分 |",
             "|---|---:|---:|---:|---:|"]
    for name, arm in summary["arms"].items():
        parts.append("| " + " | ".join([LABELS[name], *(f"{arm['joint'][k]:.4f}" for k in previous.METRICS)]) + " |")
    parts += ["", "| 学生版本 | 推理 | mAP50 | 命中／676 | 漏检 | 误报 | 极小命中／53 | 重叠命中／164 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, arm in summary["arms"].items():
        for mode, title in (("native", "原生"), ("joint", "联合")):
            d = arm["detection"][mode]
            parts.append(f"| {LABELS[name]} | {title} | {d['map50']:.4f} | {d['TP']} | {d['FN']} | {d['FP']} | "
                         f"{d['tiny_hits']} | {d['crowded_hits']} |")
    parts += ["", "## 同图同框的变化", "",
              "表内变化方向为后者减前者。极小框面积低于图像面积的 1%，重叠框至少半数面积与另一个真值相交。"
              "固定工作点要求置信度与同类 IoU 均至少为 0.50。两组误报也按同图、同类、IoU 至少 0.50 一一配对。", "",
              "| 比较 | 推理 | mAP50 变化 | 全部找回／丢失 | 极小找回／丢失 | 重叠找回／丢失 | 误报新增／消除 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key, entry in summary["paired"].items():
        after, before = key.split("_vs_")
        for mode, title in (("native", "原生"), ("joint", "联合")):
            r = entry[mode]
            cells = [f"{len(r['instances'][g]['gained'])}／{len(r['instances'][g]['lost'])}" for g in ("all", "tiny", "crowded")]
            parts.append("| " + " | ".join([f"{LABELS[before]} → {LABELS[after]}", title, f"{r['map50_delta_pp']:+.4f}",
                                              *cells, f"{r['FP']['added']}／{r['FP']['removed']}"]) + " |")
    parts += ["", "## 联合推理验收", "", "| 预设条件 | 实际值 | 结果 |", "|---|---:|---|"]
    th = summary["thresholds"]
    checks = [
        ("tiny_absolute", f"极小命中 ≥ {th['kd_tiny_min']}", str(obs["tiny_hits"])),
        ("tiny_increment", f"相对纯真值极小命中净增 ≥ {th['kd_minus_truth_tiny_min']}", f"{obs['tiny_delta']:+d}"),
        ("map_improves", "相对纯真值 mAP50 提升 > 0", f"{obs['kd_minus_truth']['map50']:+.4f}"),
        ("mean_improves", "相对纯真值综合分提升 > 0", f"{obs['kd_minus_truth']['mean']:+.4f}"),
        ("mean_retained", f"相对 A0 起点综合分变化 ≥ {th['kd_minus_base_mean_min_pp']:.2f}", f"{obs['kd_minus_base']['mean']:+.4f}"),
        ("new_fp_budget", f"相对纯真值新增误报 ≤ {th['new_fp_max']}", str(obs["unmatched_new_fp"])),
    ]
    for key, description, observed in checks:
        parts.append(f"| {description} | {observed} | {'通过' if decision['checks'][key] else '未通过'} |")
    archive = summary["archive_truth"]
    a = summary["arms"]["A0_truth"]
    parts += ["", "## 纯真值对照复核", "",
              f"归档纯真值训练的原生检测为 79.8078，联合检测为 80.7393，综合分为 85.5557。本次分别为 "
              f"{a['detection']['native']['map50']:.4f}、{a['joint']['map50']:.4f}、{a['joint']['mean']:.4f}。"
              f"各项分数容差为 {archive['metric_tolerance_pp']:.3f} 个百分点，逐框汇总计数要求精确相同。"
              f"本次{'满足' if archive['scores_reproduced'] else '未满足'}该复现标准。六项验收均使用本次配对纯真值臂。",
              "", "逐实例命中记录见 `yolo26_kd_instances.csv`，误报匹配明细见 `yolo26_kd_fp.csv`。"]
    return "\n".join(parts) + "\n"


def finish(out: Path):
    import run_wsp

    root = Path(out)
    stats, data = {}, {}
    for name in GROUP.values():
        stats[name], data[name] = read_arm(root, name, run_wsp)
    groups = {"A0": GROUP}
    pairs = previous.pairs_for(groups)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        paired = previous.paired_artifacts(stage, data, pairs)
        checked_pairs(pairs, paired, stats)
        success = previous.select_success(GROUP, stats, paired, previous.THRESHOLDS)
        summary = dict(status=success["status"], success={"A0": success}, groups=groups,
                       images=315, instances=676, tiny=53, crowded=164,
                       arms=stats, paired=paired, thresholds=dict(previous.THRESHOLDS),
                       archive_truth=archive_comparison(stats[GROUP["truth"]]),
                       verification=dict(validation_ids_sha256=previous.IDS_SHA, order_and_uniqueness_checked=True,
                                         ledger_hashes_checked=True, same_gt_and_image_size_checked=True,
                                         native_and_joint_metrics_recomputed=True, per_class_pair_totals_checked=True,
                                         score_receipt_sha256={n: previous.file_sha(root / "score" / (n+".json")) for n in stats}),
                       instances_sha256=previous.file_sha(stage / "selective_instances.csv"),
                       fp_sha256=previous.file_sha(stage / "selective_fp.csv"))
        (stage / "YOLO26l教师蒸馏对照.md").write_text(render(summary), encoding="utf-8")
        previous.json_write(stage / "yolo26_kd_summary.json", summary)
        for source, target in (("selective_instances.csv", "yolo26_kd_instances.csv"),
                               ("selective_fp.csv", "yolo26_kd_fp.csv"),
                               ("YOLO26l教师蒸馏对照.md", "YOLO26l教师蒸馏对照.md"),
                               ("yolo26_kd_summary.json", "yolo26_kd_summary.json")):
            os.replace(stage / source, root / target)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    result = finish(cli.parse_args().out)
    print("YOLO26_KD_SCORING_COMPLETE", result["status"], flush=True)
