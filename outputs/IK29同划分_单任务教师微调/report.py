"""Assemble the score table and independently validate the final evidence bundle."""

import argparse
import csv
import math
from pathlib import Path

from teacher_data import COURSE, COURSE_ROOT, HERE, VOC_CLASSES, audit_split, digest, load_truth, read_json
from train_teacher import TASKS, course_score, read_predictions

REFERENCES = {
    "classification": ("ConvNeXt V2-Large", "Macro-F1", 49.84884947326108, 88.73),
    "segmentation": ("SegFormer-B4", "mIoU", 38.07255665788106, 83.19),
}


def checked_results(root, output):
    train, val, _ = audit_split(root)
    labels, masks = load_truth(root, val)
    if (output / "train_ids.txt").read_text(encoding="utf-8").split() != train:
        raise ValueError("The archived training IDs changed")
    if (output / "validation_ids.txt").read_text(encoding="utf-8").split() != val:
        raise ValueError("The archived validation IDs changed")
    rows = []
    for task, truth in (("classification", labels), ("segmentation", masks)):
        base = output / task
        outcome = read_json(base / "训练完成.json")
        proof = read_json(base / "独立复评.json")
        config = read_json(base / "配置.json")
        history = read_json(base / "逐轮记录.json")
        audit = read_json(base / "预检.json")
        predicted = read_predictions(base / "逐图预测.zip", task, val, truth)
        score = course_score(task, predicted, truth)
        best = max(history, key=lambda row: row["score"])
        scheduled_steps = math.ceil(len(train) / TASKS[task][0])
        if (len(history) != outcome["epochs_run"] or len(history) > TASKS[task][1]
                or any(row["epoch"] != i or row["train_images"] != len(train) or row["updates"] != scheduled_steps
                       for i, row in enumerate(history, start=1))):
            raise ValueError(f"{task}: missing rows, images or optimizer updates")
        if (best["epoch"] != proof["epoch"] or proof["epoch"] != outcome["best_epoch"]
                or not math.isclose(score, best["score"], rel_tol=0, abs_tol=1e-12)
                or not math.isclose(score, proof["score"], rel_tol=0, abs_tol=1e-12)
                or not math.isclose(score, outcome["best_score"], rel_tol=0, abs_tol=1e-12)
                or not proof["strict_reload"] or proof["images"] != len(val)):
            raise ValueError(f"{task}: selected epoch or replay score does not match the record")
        if (digest(base / "best.pth") != proof["weight_sha256"] or outcome["best_sha256"] != proof["weight_sha256"]
                or digest(base / "last.pth") != outcome["last_sha256"]
                or digest(base / "逐图预测.zip") != proof["predictions_sha256"]
                or digest(COURSE / "metrics.py") != proof["metrics_sha256"]):
            raise ValueError(f"{task}: inconsistent artifacts")
        if (not all(check["frozen_weights_unchanged"] and check["head_changed"] and
                    check["late_weights_changed"] == check["unfrozen_late_stages"] for check in audit["checks"])
                or audit["chosen"] != config["physical_batch"]):
            raise ValueError(f"{task}: preflight flag or selected batch inconsistent")
        rows.append((task, config, history, proof, score))
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)


def write_report(output, rows):
    scores = [["模型", "任务", "指标", "验证图", "最优轮次", "实际训练轮次", "分数_pct",
               "官方头零微调_pct", "IK29原生_pct", "较官方头变化_pp", "较IK29变化_pp", "权重SHA256"]]
    classes = [["任务", "类别", "指标", "分数_pct", "TP", "FP", "FN"]]
    table, batches = [], []
    for task, config, history, proof, score in rows:
        name, metric, official, ik29 = REFERENCES[task]
        pct = score * 100
        scores.append([name, task, metric, proof["images"], proof["epoch"], len(history), f"{pct:.6f}",
                       f"{official:.6f}", f"{ik29:.2f}", f"{pct-official:+.6f}", f"{pct-ik29:+.6f}",
                       proof["weight_sha256"]])
        table.append(f"| {name} | {metric} | **{pct:.4f}%** | {proof['epoch']} / {len(history)} | "
                     f"{official:.4f}% | {ik29:.2f}% | {pct-ik29:+.4f} |")
        best_row = history[proof["epoch"] - 1]
        batches.append(f"| {name} | {config['physical_batch']} | {config['effective_batch']} | "
                       f"{best_row['updates']} | "
                       f"{sum(row['train_seconds'] + row['validation_seconds'] for row in history) / 60:.1f} |")
        detail = proof["details"]
        names = VOC_CLASSES if task == "classification" else ("background", *VOC_CLASSES)
        for i, label in enumerate(names):
            counts = [detail[k][i] for k in ("tp", "fp", "fn")] if task == "classification" else ["", "", ""]
            classes.append([task, label, "F1" if task == "classification" else "IoU",
                            f"{detail['scores'][i] * 100:.6f}", *counts])
    write_csv(output / "单任务分数.csv", scores)
    write_csv(output / "逐类分数.csv", classes)
    text = [
        "# IK29 同划分单任务教师微调",
        "",
        "两位教师分别使用全部 1,258 张 IK29 训练图。分类使用 Meta 官方 ConvNeXt V2-Large 骨干与随机初始化课程分类头。分割使用 NVIDIA 官方 MiT-B4 编码器与完整随机初始化的课程分割头。",
        "",
        "| 教师 | 指标 | 微调后 | 最佳轮次 / 实际轮次 | 官方头零微调 | IK29 原生 | 较 IK29 变化（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
        "315 张固定验证图参与每轮选模。分类按 sigmoid ≥0.50 计算 20 类 Macro-F1 并跳过 difficult 标签。分割在原图尺寸计算含背景的 21 类 mIoU，只忽略真值 255。官方零微调使用官方输出头的固定类别映射，IK29 原生参考取组员交付的四位小数分数。",
        "",
        "## 运行和复评",
        "",
        "| 教师 | 物理批量 | 有效批量 | 每轮更新 | 训练和评测分钟数 |",
        "|---|---:|---:|---:|---:|",
        *batches,
        "",
        "前 3 轮更新随机课程头，第 4 轮起同时微调骨干后两级。训练用 BF16，验证用 FP32。各教师的预检 JSON 保存四档批量吞吐和冻结检查，逐轮记录保存训练与评测用时。表中用时合计训练和验证。",
        "",
        "新进程严格加载最佳权重后重新预测全部 315 张，并通过课程评分代码对预测归档独立评分。归档中的两个主分与各自最佳轮完全一致。可依据 SHA256SUMS 核对文件。",
        "",
        "分类检查点的 PyTorch 版本字段已规范为字符串，分割首轮记录已从课程评分返回值中提取标量 mIoU。两项修正均逐条核验了检查点的全部张量数据，随后完成独立复评。 [分类修正记录](classification/训练完成.json) · [分割修正记录](segmentation/首轮记录修正.json)",
        "",
        "## 重算入口",
        "",
        "在此目录用训练时的 Python 环境运行下列复评命令。将 verify 改为 train 可启动或恢复相应教师的训练。",
        "",
        "~~~powershell",
        "python -B -X utf8 train_teacher.py verify --task classification",
        "python -B -X utf8 train_teacher.py verify --task segmentation",
        "python -B -X utf8 report.py --check",
        "~~~",
        "",
    ]
    (output / "实验报告.md").write_bytes("\n".join(text).encode())
    names = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and
                   "__pycache__" not in p.parts and not p.name.endswith(".partial"))
    lines = [f"{digest(path)}  {path.relative_to(output).as_posix()}" for path in names]
    (output / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode())


def check_manifest(output):
    for line in (output / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if digest(output / relative) != expected:
            raise ValueError(f"Hash mismatch: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, default=COURSE_ROOT)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = checked_results(args.course_root, args.output)
    if args.check:
        check_manifest(args.output)
    else:
        write_report(args.output, rows)
    for task, _, history, proof, score in rows:
        print(f"{task} epoch {proof['epoch']}/{len(history)} verified at {100*score:.6f}%")


if __name__ == "__main__":
    main()
