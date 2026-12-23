"""Score the six VOC students under matched native and joint inference."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np


STARTS = ("E21", "Best", "Init")
ARMS = tuple(f"{start}-{arm}" for start in STARTS for arm in ("GT", "KD"))
MODES = ("native", "joint")
METRICS = ("macro_f1", "map50", "miou", "mean")
TRACE_KEYS = ("kd_native", "kd_joint", "joint_gt", "joint_kd", "interaction")
TITLES = {
    "kd_native": "蒸馏增益 · 原生",
    "kd_joint": "蒸馏增益 · 联合",
    "joint_gt": "联合推理增益 · 纯真值",
    "joint_kd": "联合推理增益 · 三教师",
    "interaction": "蒸馏与联合推理交互",
}
SHA_START = {
    "E21": "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f",
    "Best": "1dc6c9b07a2784fcdf3f0bc6e7292ef8e107f06bf06ad711bd3534408cd36ed8",
}
SPLIT_SHA = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
RULE_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
BATCH = 6
REPEATS = 2000
BOOTSTRAP_SEED = 20261208
SCORE_CFG = {"canvas": 512, "class_threshold": .5, "score_threshold": .05, "nms_iou": .6}


def effects(raw_gt, joint_gt, raw_kd, joint_kd):
    observed_native = raw_kd - raw_gt
    observed_joint = joint_kd - joint_gt
    return dict(zip(TRACE_KEYS, (
        observed_native, observed_joint, joint_gt - raw_gt, joint_kd - raw_kd, observed_joint - observed_native,
    ), strict=True))


def resampling_weights(size, repeats, chunk_size=64):
    if min(size, repeats, chunk_size) <= 0:
        raise ValueError("Bootstrap needs positive counts")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, repeats, chunk_size):
        indices = rng.integers(size, size=(min(chunk_size, repeats - start), size))
        yield np.stack([np.bincount(draw, minlength=size) for draw in indices])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_training(runs, score, split_path):
    """Lock checkpoint identity and the matched optimizer/epoch protocol before scoring."""
    manifests = {}
    source_configs = {}
    for name in ARMS:
        start, arm = name.split("-")
        checkpoint = runs / name / "student.pth"
        manifest = read_json(runs / name / "manifest.json")
        history = manifest["history"]
        expected = {"status": "complete", "start": start, "arm": arm, "seed": 42, "epochs": 50,
                    "effective_batch": 16, "optimizer_steps": 3950, "split_sha256": score.file_sha(split_path),
                    "student_sha256": score.file_sha(checkpoint)}
        score.check(all(manifest[key] == value for key, value in expected.items()), f"Unmatched training proof: {name}")
        score.check(len(history) == 50 and all(
            row["epoch"] == i and row["images"] == 1258 and row["optimizer_steps"] == 79
            for i, row in enumerate(history, 1)
        ), f"Incomplete epoch history: {name}")
        score.check(start not in SHA_START or manifest["checkpoint_sha256"] == SHA_START[start],
                    f"Unexpected initialization for {name}")
        score.check(bool(manifest["cache_manifests_sha256"]) == (arm == "KD"), f"Unexpected teacher cache: {name}")
        source_configs[name] = (
            manifest["batch"], manifest["precision"], manifest["source_sha256"],
            tuple(row["order_sha256"] for row in history),
        )
        manifests[name] = manifest
    score.check(len(set(source_configs.values())) == 1, "Student arms used different batch, precision, code or data order")
    trained_with = manifests["E21-KD"]["cache_manifests_sha256"]
    score.check(set(trained_with) == {"cls", "seg", "det"} and all(
        manifests[f"{start}-KD"]["cache_manifests_sha256"] == trained_with for start in STARTS
    ), "Students did not use the same three teacher caches")
    for start in STARTS:
        score.check(manifests[f"{start}-GT"]["checkpoint_sha256"] == manifests[f"{start}-KD"]["checkpoint_sha256"],
                    f"GT and KD did not start from the same weights: {start}")
    return manifests


def synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def forward_checkpoint(course, legacy, args, ids, checkpoint_path, checkpoint_sha, *, smoke=False):
    import torch

    score = legacy.score
    ckpt = course.load_checkpoint(checkpoint_path)
    cfg = {**SCORE_CFG, **ckpt.get("args", {})}
    score.check(all(cfg[key] == value for key, value in SCORE_CFG.items()), "Unexpected course scoring settings")
    score.check(ckpt.get("joint_recipe", course.RULE) == course.RULE, "The checkpoint requests different inference rules")
    model = course.MultiTaskModel(course.build_backbone(None, pretrained=False), course.MultiTaskHeads())
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    device = torch.device(args.device)
    model = model.to(device).float().eval().requires_grad_(False)
    ds = course.VOCMultiTask(args.data_root, ids, False, canvas=512, with_original=True)
    native_time, joint_time, timed_images = 0.0, 0.0, 0
    rows = []
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for offset in range(0, len(ids), BATCH):
            batch = [ds[index] for index in range(offset, min(offset + BATCH, len(ids)))]
            images = torch.stack([sample["image"] for sample in batch]).to(device=device, dtype=torch.float32)
            geometry = [sample["geometry"] for sample in batch]
            synchronize(torch, device)
            started = time.perf_counter()
            outputs = model(images, geometry)
            native = model.heads.predict(outputs, geometry, class_threshold=.5, score_threshold=.05, nms_iou=.6)
            synchronize(torch, device)
            native_end = time.perf_counter()
            joint = [course.apply_selected(prediction, logits, geo, course.RULE) for prediction, logits, geo in
                     zip(native, outputs["segmentation"], geometry, strict=True)]
            synchronize(torch, device)
            joint_end = time.perf_counter()
            if offset > 0 or len(ids) <= BATCH:
                timed_images += len(batch)
                native_time += native_end - started
                joint_time += joint_end - native_end
            for sample, before, after in zip(batch, native, joint, strict=True):
                score.check(all(torch.equal(before[key], after[key]) for key in ("boxes", "labels")),
                            f"Joint prediction changed native box correspondence: {sample['image_id']}")
                before_row, after_row = course.row_record(sample, before), course.row_record(sample, after)
                after_row.update(size=list(sample["original_size"]), native_scores=before_row["pred"]["scores"],
                                 native_tasks={key: before_row[key] for key in legacy.NATIVE_FIELDS})
                rows.append(after_row)
    score.check([row["id"] for row in rows] == list(ids), "Inference order changed")
    if smoke:
        return rows, {"images": len(rows), "image_forwards": len(rows), "checkpoint_sha256": checkpoint_sha,
                      "precision": "FP32", "both_modes": True}
    result = score.describe(course, rows)
    result["native"] = legacy.native_metrics(course, rows)
    legacy.head_only.verify_metrics(result["native"]["map50"], result["detection"]["native"]["map50"], "native AP50")
    result.update(
        images=len(rows), image_forwards=len(rows), batch=BATCH, precision="FP32", view="original",
        ids_sha256=score.id_sha(ids), checkpoint_sha256=checkpoint_sha,
        latency={"timed_images": timed_images, "native_ms_per_image": native_time * 1000 / timed_images,
                 "joint_extra_ms_per_image": joint_time * 1000 / timed_images,
                 "joint_ms_per_image": (native_time + joint_time) * 1000 / timed_images},
    )
    return rows, result


def collect_arm(course, legacy, args, name, ids, manifest):
    score = legacy.score
    root = args.out / "score"
    root.mkdir(exist_ok=True, parents=True)
    checkpoint = args.runs / name / "student.pth"
    digest = manifest["student_sha256"]
    receipt, ledger = root / (name + ".json"), root / (name + ".jsonl.gz")
    if receipt.is_file() and ledger.is_file():
        prior, rows = legacy.head_only.read_arm(args.out, name, course)
        score.check(prior["checkpoint_sha256"] == digest, f"Cached {name} score uses a different student")
        legacy.head_only.verify_metrics(legacy.native_metrics(course, rows), prior["native"], name + ".native")
        return prior, rows
    print("SCORE_START", name, flush=True)
    rows, result = forward_checkpoint(course, legacy, args, ids, checkpoint, digest)
    temporary = ledger.with_suffix(".partial")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(ledger)
    result.update(name=name, ledger_sha256=score.file_sha(ledger), epochs=manifest["epochs"],
                  optimizer_steps=manifest["optimizer_steps"], starting_sha256=manifest["checkpoint_sha256"])
    score.json_write(receipt, result)
    print("SCORE_DONE", name, result["native"]["mean"], result["joint"]["mean"], flush=True)
    return result, rows


def point_and_intervals(rows, metrics, box_iou):
    from evaluate_feature import RankedEvaluation

    ids = [row["id"] for row in rows[ARMS[0]]]
    for name in ARMS:
        if [row["id"] for row in rows[name]] != ids:
            raise ValueError(f"Different paired validation rows in {name}")
    evaluations = {(name, mode): RankedEvaluation(rows[name], mode, box_iou) for name in ARMS for mode in MODES}
    observed = {(name, mode): np.asarray([metrics[name][mode][key] for key in METRICS])
                for name in ARMS for mode in MODES}
    ones = np.ones((1, len(ids)), dtype=np.int64)
    for key, evaluation in evaluations.items():
        np.testing.assert_allclose(evaluation.score(ones)[0], observed[key], rtol=0, atol=1e-8, err_msg=str(key))

    def for_start(values, start):
        return effects(*(values[f"{start}-{arm}", mode] for arm in ("GT", "KD") for mode in MODES))

    estimates = {start: {name: [] for name in TRACE_KEYS} for start in STARTS}
    for spec in resampling_weights(len(ids), REPEATS):
        archive = {key: evaluation.score(spec) for key, evaluation in evaluations.items()}
        for start in STARTS:
            for name, value in for_start(archive, start).items():
                estimates[start][name].append(value)

    result = {}
    for start in STARTS:
        result[start] = {}
        for name, expected in for_start(observed, start).items():
            low, high = np.quantile(np.concatenate(estimates[start][name]), [.025, .975], axis=0)
            result[start][name] = {
                key: {"delta_pp": float(point), "low": float(lo), "high": float(hi)}
                for key, point, lo, hi in zip(METRICS, expected, low, high, strict=True)
            }
    return result


def write_report(folder, result):
    mode_titles = {"native": "原生", "joint": "联合"}
    lines = [
        "# AMD VOC 多教师特征蒸馏实验", "",
        "每组训练 50 轮、每轮 79 步。固定 315 张原图，每张图只运行一次学生 FP32 前向。",
        "联合推理沿用课程固定规则。综合分为分类 Macro-F1、检测 mAP50、分割 mIoU 的等权平均。", "",
        "| 模型 | 推理 | Macro-F1 | mAP50 | mIoU | 综合分 | 极小框 /53 | 重叠框 /164 | 误报 | 推理 ms/图 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        arm = result["arms"][name]
        for mode, title in mode_titles.items():
            d = arm["detection"][mode]
            fields = [
                name, title, *(f"{arm[mode][key]:.4f}" for key in METRICS),
                str(d["tiny_hits"]), str(d["crowded_hits"]), str(d["FP"]),
                f"{arm['latency'][mode + '_ms_per_image']:.2f}",
            ]
            lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "", "推理耗时为同步 GPU 前向和对应后处理的平均值，去掉第一批预热。",
        "联合耗时包含原生步骤与联合规则的追加开销。", "",
        "| 起点 | 比较 | 分类 Δ | 检测 Δ | 分割 Δ | 综合 Δ | 综合 Δ 的 95% 配对区间 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for start in STARTS:
        for name in TRACE_KEYS:
            trace = result["paired_effects_pp"][start][name]
            ci = trace["mean"]
            lines.append("| " + " | ".join(
                [start, TITLES[name], *(f"{trace[key]['delta_pp']:+.4f}" for key in METRICS),
                 f"[{ci['low']:+.4f}, {ci['high']:+.4f}]"]
            ) + " |")
    lines += [
        "", "差值单位为百分点。每次重采样对全部学生和推理模式使用同一批有放回抽取的图像，并重算全套指标。",
        "区间描述同批课程验证图的变化，训练使用种子 42。", "",
        "[逐图原生与联合指标](score/) · [逐目标配对](paired/selective_instances.csv) · "
        "[逐误报配对](paired/selective_fp.csv) · [完整结论 JSON](summary.json)", "",
    ]
    path = folder / "实验结论.md"
    partial = path.with_suffix(".partial")
    partial.write_text("\n".join(lines), encoding="utf-8")
    partial.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data-root", "split", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if (args.smoke_checkpoint is None and (args.runs is None or args.limit is not None)
            or args.limit is not None and not 1 <= args.limit <= 315):
        parser.error("Use --runs for the full rubric, or --smoke-checkpoint with an optional --limit")

    from evaluate_feature import _legacy
    legacy, course = _legacy()
    score = legacy.score
    score.check(score.file_sha(args.split) == SPLIT_SHA, "Split file does not match the fixed course protocol")
    score.check(score.file_sha(course.RULE_PATH / "overall_rules.py") == RULE_SHA, "Unexpected joint inference source")
    ids = read_json(args.split)["validation"]
    score.check(score.id_sha(ids) == score.IDS_SHA and len(ids) == len(set(ids)) == 315, "Unexpected validation split")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.smoke_checkpoint is not None:
        _, proof = forward_checkpoint(course, legacy, args, ids[:args.limit or 4], args.smoke_checkpoint,
                                      score.file_sha(args.smoke_checkpoint), smoke=True)
        score.json_write(args.out / "smoke.json", proof)
        print("SCORE_SMOKE_OK", proof, flush=True)
        return

    manifests = validate_training(args.runs, score, args.split)
    metrics, rows = {}, {}
    for name, manifest in manifests.items():
        metrics[name], rows[name] = collect_arm(course, legacy, args, name, ids, manifest)
    paired = args.out / "paired"
    paired.mkdir(exist_ok=True)
    comparisons = [(f"{start}-KD", f"{start}-GT") for start in STARTS]
    paired_stats = score.paired_artifacts(paired, rows, comparisons)
    legacy.head_only.checked_pairs(comparisons, paired_stats, metrics)
    result = {
        "status": "complete", "images": len(ids), "cells": len(ARMS) * len(MODES), "seed": 42,
        "split_sha256": SPLIT_SHA, "joint_rules_sha256": RULE_SHA,
        "bootstrap": {"repeats": REPEATS, "seed": BOOTSTRAP_SEED, "unit": "image", "confidence": .95},
        "arms": metrics, "paired_effects_pp": point_and_intervals(rows, metrics, course.box_iou),
        "detection_pairs": paired_stats, "teacher_cache_sha256": manifests["E21-KD"]["cache_manifests_sha256"],
    }
    write_report(args.out, result)
    score.json_write(args.out / "summary.json", result)
    print("EVALUATION_COMPLETE", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
