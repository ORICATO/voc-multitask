"""Summarize the two completed 201-image development evaluations."""

import csv
import math
from pathlib import Path

from teacher_data import digest, read_json
from voc_heads.geometry import VOC_CLASSES

ROOT = Path(__file__).resolve().parent


def main():
    summary, per_class = [], []
    report_rows = []
    for task, metric in (("classification", "Macro-F1"), ("segmentation", "mIoU")):
        run = ROOT / task
        outcome = read_json(run / "训练完成.json")
        proof = read_json(run / "独立复评.json")
        if (proof["images"] != 201 or not proof["strict_reload"]
                or proof["epoch"] != outcome["best_epoch"]
                or not math.isclose(proof["score"], outcome["best_score"], rel_tol=0, abs_tol=1e-12)
                or proof["weight_sha256"] != digest(run / "best.pth")
                or proof["predictions_sha256"] != digest(run / "逐图预测.zip")):
            raise ValueError(f"Incomplete or inconsistent artifacts for {task}")
        summary.append((task, metric, 201, proof["epoch"], outcome["epochs_run"],
                        f"{proof['score'] * 100:.6f}", proof["weight_sha256"]))
        history = read_json(run / "逐轮记录.json")
        best = max(history, key=lambda row: row["score"])
        expected_steps = 67 if task == "classification" else 133
        if (len(history) != outcome["epochs_run"] or best["epoch"] != proof["epoch"]
                or any(row["epoch"] != i or row["train_images"] != 1057 or row["updates"] != expected_steps
                       for i, row in enumerate(history, start=1))):
            raise ValueError(f"Incorrect training history for {task}")
        if outcome["last_sha256"] != digest(run / "last.pth"):
            raise ValueError(f"Recovery point changed for {task}")
        name = "ConvNeXt V2-Large" if task == "classification" else "SegFormer-B4"
        report_rows.append(f"| {name} | {metric} | **{100 * proof['score']:.4f}%** | "
                           f"{proof['epoch']} / {outcome['epochs_run']} | {expected_steps} |")
        labels = VOC_CLASSES if task == "classification" else ("background", *VOC_CLASSES)
        per_class.extend((task, name, f"{value * 100:.6f}")
                         for name, value in zip(labels, proof["details"]["scores"], strict=True))
    for name, header, rows in (
        ("单任务分数.csv", ("task", "metric", "images", "best_epoch", "epochs_run", "score_pct", "sha256"), summary),
        ("逐类分数.csv", ("task", "class", "score_pct"), per_class),
    ):
        with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    lines = [
        "# 两位 VOC 教师的开发集选模实验",
        "",
        "在 RTX 4070 Ti SUPER 上分别使用 1,057 张训练图，从官方预训练骨干和种子 42 随机初始化的课程头开始训练。前 3 轮只训练课程头，之后解冻骨干的后两个阶段。训练用 BF16，评分用 FP32。",
        "",
        "| 教师 | 指标 | 201 张开发图 | 最佳轮次 / 实际轮次 | 每轮更新 |",
        "|---|---|---:|---:|---:|",
        *report_rows,
        "",
        "201 张开发图用于选轮次和复评。分类按固定 0.50 阈值报告 20 类 Macro-F1，忽略 difficult 标签。分割在原图尺寸计算含背景的 21 类 mIoU，只忽略真值 255。",
        "",
        "已在新进程中严格加载各自最佳权重，复跑全部 201 张图，并从逐图预测独立复算。划分及哈希详见数据核验记录。",
        "",
    ]
    validation = ROOT / "验证集分数.csv"
    if validation.exists():
        with validation.open(encoding="utf-8-sig", newline="") as stream:
            course_rows = list(csv.DictReader(stream))
        lines += [
            "## 固定权重的课程验证集复评",
            "",
            "| 教师 | 指标 | 315 张课设验证图 | 此前 1,258 图训练并在 315 图选模 | 变化（百分点） |",
            "|---|---|---:|---:|---:|",
            *(f"| {row['task']} | {row['metric']} | {float(row['validation_pct']):.4f}% | "
              f"{float(row['historical_1258_train_315_selection_pct']):.4f}% | {float(row['delta_pp']):+.4f} |"
              for row in course_rows),
            "",
            "本轮两份权重先在 201 张开发图上锁定，再评估固定 315 张课设验证图。差值包含训练集大小和选模方式共同变化的影响。",
            "",
        ]
    (ROOT / "实验报告.md").write_bytes("\n".join(lines).encode())
    entries = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS" and not path.name.endswith(".partial") and "__pycache__" not in path.parts:
            entries.append(f"{digest(path)}  {path.relative_to(ROOT).as_posix()}")
    (ROOT / "SHA256SUMS").write_bytes(("\n".join(entries) + "\n").encode())
    print("Both 201-image development runs verified. Read 单任务分数.csv", flush=True)


if __name__ == "__main__":
    main()
