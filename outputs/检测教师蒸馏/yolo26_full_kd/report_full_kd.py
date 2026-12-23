"""Score the fixed A0, C3 supervised and all-target YOLO26 distillation students."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import torch


HERE = Path(__file__).resolve()
prior_code = Path(os.environ.get("VOC_YOLO_KD_CODE", HERE.parents[1] / "yolo26_kd"))
if prior_code.is_dir() and str(prior_code) not in sys.path:
    sys.path.append(str(prior_code))
import report_yolo_kd as head_only

score = head_only.previous
GROUP = {"base": "A0_base", "truth": "A0_c3_truth", "kd": "A0_c3_full_yolo"}
LABELS = {"A0_base": "A0 起点", "A0_c3_truth": "C3 纯真值", "A0_c3_full_yolo": "C3 全目标蒸馏"}
ARCHIVE_SHA = "bad68065ee4cc4e9903974f217ba9e80a5fb4b01c56104994b5427997ec19f61"
NATIVE_FIELDS = ("cls", "cm", "small_cls", "crowd_detect", "tiny_detect")


def native_metrics(course, rows):
    native = []
    for row in rows:
        fields = row["native_tasks"]
        score.check(set(fields) == set(NATIVE_FIELDS), "Incomplete native classification or segmentation evidence")
        native.append({**row, **fields, "pred": score.prediction(row, "native")})
    return course.summarize(native)


@torch.inference_mode()
def score_one(model, ds, cfg, ids, name, root, *, checkpoint_sha256=None):
    import run_wsp as course

    root = Path(root)
    dest = root / "score"
    dest.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    lookup = {iid: i for i, iid in enumerate(ds.ids)}
    score.check(name in GROUP.values() and re.fullmatch(r"[a-f0-9]{64}", checkpoint_sha256 or ""),
                "Unknown arm or missing checkpoint SHA-256")
    if name == GROUP["base"]:
        score.check(checkpoint_sha256 == score.BASE_SHA[name], "Unexpected starting checkpoint")
    score.check(len(ids) == len(set(ids)) == 315 and score.id_sha(ids) == score.IDS_SHA and set(ids) <= lookup.keys(),
                "Incorrect ordered course validation IDs")
    score.check(not model.training and not ds.train and ds.canvas == 512 and ds.with_original
                and all(p.dtype == torch.float32 for p in model.parameters()), "Expected native FP32 evaluation")
    score.check([cfg[k] for k in ("class_threshold", "score_threshold", "nms_iou")] == [.5, .05, .6],
                "Different inference thresholds")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    device = next(model.parameters()).device
    print("SCORE_START", name, flush=True)
    with torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, len(ids), 6):
            batch = [ds[lookup[i]] for i in ids[start:start + 6]]
            geometry = [s["geometry"] for s in batch]
            images = torch.stack([s["image"] for s in batch]).to(device=device, dtype=torch.float32)
            outputs = model(images, geometry)
            raw = model.heads.predict(outputs, geometry, class_threshold=.5, score_threshold=.05, nms_iou=.6)
            for i, (s, g, p) in enumerate(zip(batch, geometry, raw, strict=True)):
                native = course.row_record(s, p)
                joint = course.apply_selected(p, outputs["segmentation"][i], g, course.RULE)
                score.check(torch.equal(p["boxes"], joint["boxes"]) and torch.equal(p["labels"], joint["labels"]),
                            "Joint readout changed detection box correspondence")
                row = course.row_record(s, joint)
                row.update(size=list(s["original_size"]), native_scores=native["pred"]["scores"],
                           native_tasks={key: native[key] for key in NATIVE_FIELDS})
                rows.append(row)
    score.check([r["id"] for r in rows] == ids, "Model output order differs from validation order")
    measured = score.describe(course, rows)
    measured["native"] = native_metrics(course, rows)
    score.verify_base(name, measured)
    head_only.verify_metrics(measured["native"]["map50"], measured["detection"]["native"]["map50"], "native AP50")
    ledger = dest / (name + ".jsonl.gz")
    temporary = ledger.with_suffix(".partial")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(temporary, ledger)
    measured.update(name=name, images=len(rows), image_forwards=len(rows), batch=6, precision="FP32", view="original",
                    ids_sha256=score.IDS_SHA, checkpoint_sha256=checkpoint_sha256, ledger_sha256=score.file_sha(ledger))
    score.json_write(dest / (name + ".json"), measured)
    print("SCORE_DONE", name, measured["joint"]["mean"], flush=True)
    return measured


def archive(prior):
    path = Path(prior) / "yolo26_kd_summary.json"
    score.check(score.file_sha(path) == ARCHIVE_SHA, "Wrong archived head-only YOLO26 evaluation")
    source = json.loads(path.read_bytes())
    score.check(source["images"] == 315 and source["instances"] == 676 and source["tiny"] == 53
                and source["crowded"] == 164 and source["verification"]["validation_ids_sha256"] == score.IDS_SHA,
                "Historical comparison uses a different evaluation set")
    arms = {}
    for name in head_only.GROUP.values():
        arm = source["arms"][name]
        arms[name] = {k: arm[k] for k in ("joint", "detection", "checkpoint_sha256", "ledger_sha256")}
    return {"summary_sha256": ARCHIVE_SHA, "arms": arms,
            "configuration": "A0 detection-head-only training; paired truth and tiny/crowded-selective official YOLO26l KD; six epochs",
            "validation_ids_sha256": score.IDS_SHA}


def compare_to_prior(current, old):
    return {"joint_delta_pp": score.deltas(current, old),
            "detection_delta": {mode: {k: current["detection"][mode][k] - old["detection"][mode][k]
                                        for k in ("map50", "TP", "FN", "FP", "tiny_hits", "crowded_hits")}
                                for mode in ("native", "joint")}}


def render(summary):
    groups = summary["arms"]
    observed = summary["success"]["A0"]["observed"]
    result = "通过" if summary["status"] == "pass" else "未通过"
    change = observed["kd_minus_truth"]
    lines = ["# 全目标 YOLO26l 蒸馏的配对验证", "",
             f"全目标蒸馏{result}本轮验收。与同起点、同训练范围的 C3 纯真值对照相比，学生的联合综合分变化 "
             f"**{change['mean']:+.4f}** 个百分点，联合检测 mAP50 变化 **{change['map50']:+.4f}** 个百分点。"
             "两项都严格提高即通过。", "",
             "三组学生分别在固定 315 张原图上运行一次 512 输入的 FP32 前向。原生结果按各任务头直接输出评分，"
             "联合结果使用相同前向的三个任务输出，再应用课程的联合规则。综合分为分类 Macro-F1、检测 mAP50、分割 mIoU 的等权平均。", "",
             "| 学生版本 | 推理 | 分类 Macro-F1 | 检测 mAP50 | 分割 mIoU | 综合分 |",
             "|---|---|---:|---:|---:|---:|"]
    for name, arm in groups.items():
        for mode, title in (("native", "原生"), ("joint", "联合")):
            values = [f"{arm[mode][k]:.4f}" for k in score.METRICS]
            lines.append("| " + " | ".join([LABELS[name], title, *values]) + " |")
    lines += ["", "## 与本轮起点和对照的变化", "",
              "| 比较方向 | 推理 | 分类变化 | 检测变化 | 分割变化 | 综合分变化 |",
              "|---|---|---:|---:|---:|---:|"]
    for key, comparison in summary["paired"].items():
        after, before = key.split("_vs_")
        for mode, title in (("native", "原生"), ("joint", "联合")):
            values = [f"{comparison[mode+'_delta_pp'][k]:+.4f}" for k in score.METRICS]
            lines.append("| " + " | ".join([f"{LABELS[before]} → {LABELS[after]}", title, *values]) + " |")
    lines += ["", "## 检测工作点", "",
              "命中要求同类、置信度至少 0.50、IoU 至少 0.50。极小框占原图面积不足 1%，重叠框至少半数面积与另一个真值框相交。"
              "逐框诊断记录每个工作点下的命中、漏检和误报。", "",
              "| 学生版本 | 推理 | 命中／676 | 漏检 | 误报 | 极小命中／53 | 重叠命中／164 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, arm in groups.items():
        for mode, title in (("native", "原生"), ("joint", "联合")):
            d = arm["detection"][mode]
            lines.append(f"| {LABELS[name]} | {title} | {d['TP']} | {d['FN']} | {d['FP']} | {d['tiny_hits']} | {d['crowded_hits']} |")
    lines += ["", "下表比较全目标蒸馏与本轮纯真值。两组误报按同图同类、IoU 至少 0.50 一一匹配。", "",
              "| 推理 | 全部找回／丢失 | 极小找回／丢失 | 重叠找回／丢失 | 误报新增／消除 |",
              "|---|---:|---:|---:|---:|"]
    pair = summary["paired"][GROUP["kd"] + "_vs_" + GROUP["truth"]]
    for mode, title in (("native", "原生"), ("joint", "联合")):
        p = pair[mode]
        counts = [f"{len(p['instances'][g]['gained'])}／{len(p['instances'][g]['lost'])}" for g in ("all", "tiny", "crowded")]
        lines.append("| " + " | ".join([title, *counts, f"{p['FP']['added']}／{p['FP']['removed']}"]) + " |")
    lines += ["", "## 与上轮仅训练检测头的结果比较", "",
              "历史对照均从 A0 开始，仅训练检测头。历史蒸馏使用官方 YOLO26l，筛选极小或重叠目标。本轮同时改变了训练参数范围和蒸馏目标范围。"
              "同一轮两臂之差用于衡量加入蒸馏的效果，跨轮差值反映两套训练配置的总体差异。", "",
              "| 历史学生 | 联合分类 | 联合检测 | 联合分割 | 综合分 |",
              "|---|---:|---:|---:|---:|"]
    for tag, title in (("A0_truth", "检测头纯真值"), ("A0_yolo_kd", "检测头筛选蒸馏")):
        old = summary["prior_head_only"]["arms"][tag]["joint"]
        lines.append("| " + " | ".join([title, *(f"{old[k]:.6f}" for k in score.METRICS)]) + " |")
    for key, title in (("truth_vs_prior_truth", "本轮纯真值相对历史纯真值"), ("kd_vs_prior_kd", "本轮蒸馏相对历史检测头蒸馏")):
        delta = summary["vs_prior_head_only"][key]["joint_delta_pp"]
        lines += ["", f"{title}，联合分类变化 {delta['macro_f1']:+.4f}、检测变化 {delta['map50']:+.4f}、"
                  f"分割变化 {delta['miou']:+.4f}、综合分变化 {delta['mean']:+.4f} 个百分点。"]
    return "\n".join(lines) + "\n"


def finish(root, prior):
    import run_wsp as course

    root = Path(root)
    old = archive(prior)
    stats, data = {}, {}
    for name in GROUP.values():
        arm, rows = head_only.read_arm(root, name, course)
        head_only.verify_metrics(native_metrics(course, rows), arm["native"], name + ".native")
        head_only.verify_metrics(arm["native"]["map50"], arm["detection"]["native"]["map50"], name + ".native.map50")
        stats[name], data[name] = arm, rows
    pairs = score.pairs_for({"A0": GROUP})
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        paired = score.paired_artifacts(stage, data, pairs)
        head_only.checked_pairs(pairs, paired, stats)
        for after, before in pairs:
            paired[after + "_vs_" + before]["native_delta_pp"] = {
                k: stats[after]["native"][k] - stats[before]["native"][k] for k in score.METRICS}
        delta = paired[GROUP["kd"] + "_vs_" + GROUP["truth"]]["joint_delta_pp"]
        checks = {"mean_improves": delta["mean"] > 0, "map_improves": delta["map50"] > 0}
        status = "pass" if all(checks.values()) else "fail"
        compare = {"truth_vs_prior_truth": compare_to_prior(stats[GROUP["truth"]], old["arms"]["A0_truth"]),
                   "kd_vs_prior_kd": compare_to_prior(stats[GROUP["kd"]], old["arms"]["A0_yolo_kd"])}
        success = dict(status=status, checks=checks, observed={"kd_minus_truth": delta,
                       "kd_minus_base": paired[GROUP["kd"] + "_vs_" + GROUP["base"]]["joint_delta_pp"]},
                       failed=[k for k, passed in checks.items() if not passed])
        summary = dict(status=status, success={"A0": success}, groups={"A0": GROUP}, images=315, instances=676,
                       tiny=53, crowded=164, arms=stats, paired=paired, prior_head_only=old, vs_prior_head_only=compare,
                       thresholds={"kd_minus_truth_joint_mean_strictly_greater_than_pp": 0.,
                                   "kd_minus_truth_joint_map50_strictly_greater_than_pp": 0.},
                       verification=dict(validation_ids_sha256=score.IDS_SHA, arm_ledger_hashes_checked=True,
                                         paired_ids_gt_and_sizes_checked=True, native_and_joint_recomputed=True,
                                         per_class_pair_totals_checked=True,
                                         score_receipt_sha256={k: score.file_sha(root / "score" / (k+".json")) for k in stats}),
                       instances_sha256=score.file_sha(stage / "selective_instances.csv"),
                       fp_sha256=score.file_sha(stage / "selective_fp.csv"))
        (stage / "全目标YOLO26l蒸馏对照.md").write_text(render(summary), encoding="utf-8")
        score.json_write(stage / "full_kd_summary.json", summary)
        for src, dst in (("selective_instances.csv", "full_kd_instances.csv"), ("selective_fp.csv", "full_kd_fp.csv"),
                         ("全目标YOLO26l蒸馏对照.md", "全目标YOLO26l蒸馏对照.md"), ("full_kd_summary.json", "full_kd_summary.json")):
            os.replace(stage / src, root / dst)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prior", type=Path, required=True)
    args = cli.parse_args()
    print("FULL_KD_SCORING_COMPLETE", finish(args.out, args.prior)["status"], flush=True)
