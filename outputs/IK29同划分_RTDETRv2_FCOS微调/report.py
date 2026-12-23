"""Re-score the archived VOC detections and make the result bundle."""

import argparse
import csv
import math
from pathlib import Path

from detection_teacher import COURSE, COURSE_ROOT, EFFECTIVE, HERE, METRICS_SHA, VOC_CLASSES, audit_split, rescore
from teacher_data import digest, read_json

import numpy as np


def build_report(root, out, check):
    train, val, _ = audit_split(root)
    if ((out / "train_ids.txt").read_text(encoding="utf-8").split() != train
            or (out / "validation_ids.txt").read_text(encoding="utf-8").split() != val):
        raise ValueError("An archived split differs from IK29")
    target_dir = root / "INIT-KD_ep29_native" / "ground_truth_npz"
    truth = []
    for key in val:
        with np.load(target_dir / f"{key}.npz", allow_pickle=False) as archive:
            truth.append({k: archive[k] for k in ("boxes", "labels")})
    result, ap = rescore(out / "逐图预测.zip", val, truth)
    proof = read_json(out / "独立复评.json")
    finished = read_json(out / "训练完成.json")
    config = read_json(out / "配置.json")
    history = read_json(out / "逐轮记录.json")
    stage_audit = read_json(out / "预检.json")
    best = max(history, key=lambda row: row["score"])
    updates = math.ceil(len(train) / EFFECTIVE)
    if (len(history) != finished["epoch_count"]
            or any(row["epoch"] != epoch or row["updates"] != updates or row["train_images"] != len(train)
                   for epoch, row in enumerate(history, start=1))):
        raise ValueError("An epoch is missing training images or accumulated steps")
    if (best["epoch"] != finished["best_epoch"] or best["epoch"] != proof["epoch"]
            or not math.isclose(result, best["score"], rel_tol=0, abs_tol=1e-12)
            or not math.isclose(result, proof["map50"], rel_tol=0, abs_tol=1e-12)
            or not math.isclose(result, finished["best_map50"], rel_tol=0, abs_tol=1e-12)
            or not proof["strict_reload"] or proof["images"] != len(val)):
        raise ValueError("Best epoch, archive and strict reload disagree")
    if (digest(out / "best.pth") != proof["best_sha256"] or digest(out / "last.pth") != finished["last_sha256"]
            or digest(out / "逐图预测.zip") != proof["prediction_sha256"]
            or digest(COURSE / "metrics.py") != METRICS_SHA):
        raise ValueError("At least one artifact differs from its stored hash")
    if (stage_audit["chosen"] != config["physical_batch"]
            or not all(row["head_changed"] and row["frozen_unchanged"] and row["late_changed"] == row["late"]
                       for row in stage_audit["checks"])):
        raise ValueError("FCOS preflight checks differ from the run configuration")
    manifest = out / "SHA256SUMS"
    if check:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            sha, relative = line.split("  ", 1)
            if digest(out / relative) != sha:
                raise ValueError(f"Hash mismatch: {relative}")
        return result, best["epoch"], len(history)

    with (out / "单任务分数.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["模型", "验证图", "最优轮次", "实际训练轮次", "mAP50_pct", "IK29原生_pct",
                         "此前RT-DETRv2-L教师_pct", "权重SHA256"])
        writer.writerow(["R50vd COCO EMA + 课程 FCOS", len(val), best["epoch"], len(history), f"{result*100:.6f}",
                         "79.41", "91.88", proof["best_sha256"]])
    with (out / "逐类分数.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["类别", "AP50_pct"])
        writer.writerows((name, f"{value*100:.6f}") for name, value in zip(VOC_CLASSES, ap, strict=True))

    minutes = sum(row["train_seconds"] + row["validation_seconds"] for row in history) / 60
    upstream = "https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/README.md"
    body = [
        "# IK29 同划分 RT-DETRv2-L 骨干与课程 FCOS 微调",
        "",
        f"在 IK29 的 **{len(train):,} 张训练图**上训练。第 **{best['epoch']}** 轮在同一批 {len(val)} 张验证图上取得 **{result*100:.4f}% mAP50**，实际训练 **{len(history)}** 轮。",
        "",
        "| 参考 | mAP50 | 本次变化（百分点） |",
        "|---|---:|---:|",
        f"| IK29 原生检测 | 79.41% | {result*100-79.41:+.4f} |",
        f"| 此前的 RT-DETRv2-L 原结构教师 | 91.88% | {result*100-91.88:+.4f} |",
        "",
        "参考分取自服务器交付的同一验证集结果。本次教师使用课程 FCOS 结构、分阶段冻结和不同训练配方。315 张图同时用于本次选模和复评。",
        "",
        "## 训练设置",
        "",
        "从 COCO 官方 EMA 检查点严格加载 ResNet-50-vd 骨干。课程 FCOS 的横向投影接收 512、1024 和 2048 通道。FPN、分类、回归和中心度模块按课程实现重新初始化，五个回归尺度以 1 开始。"
        f" [官方模型表]({upstream})",
        "",
        f"训练使用 640×640 RGB 双线性缩放和 [0,1] 像素缩放，训练视图以 0.5 概率翻转。前 3 轮只训练 FCOS 头，其后解冻骨干的 C4、C5。有效批量 {EFFECTIVE}，实测选中物理批量 {config['physical_batch']}，每轮 {updates} 次更新。BF16 训练，FP32 验证。各轮训练和验证累计用时 {minutes:.1f} 分钟。",
        "",
        "## 复评",
        "",
        "新进程严格加载最佳权重，按课程 FCOS 的 0.05 分数阈值、0.60 类内 NMS 和每图最多 100 框解码，再用原图坐标计算 20 类 VOC 全点插值 mAP50。保存的逐图框可以复算同一分数。",
        "",
        "~~~powershell",
        "python -B -X utf8 detection_teacher.py verify",
        "python -B -X utf8 report.py --check",
        "~~~",
        "",
    ]
    (out / "实验报告.md").write_bytes("\n".join(body).encode())
    paths = sorted(p for p in out.rglob("*") if p.is_file() and p != manifest and
                   "__pycache__" not in p.parts and not p.name.endswith(".partial"))
    lines = [f"{digest(path)}  {path.relative_to(out).as_posix()}" for path in paths]
    manifest.write_bytes(("\n".join(lines) + "\n").encode())
    return result, best["epoch"], len(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, default=COURSE_ROOT)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    score, best, count = build_report(args.course_root, args.output, args.check)
    print(f"Verified FCOS detection teacher {best}/{count}, mAP50 {score*100:.6f}%", flush=True)


if __name__ == "__main__":
    main()
