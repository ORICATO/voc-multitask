"""Recompute and compare the three teacher protocols on 315 fixed course images."""

import csv
import math

from train_refit import DEV_REFERENCE, FIXED, FULL_REFERENCE, HERE, audit, t


def checked_score(directory, archive_name, expected_hash, reported_score, task, ids, truth):
    archive = directory / archive_name
    if t.digest(archive) != expected_hash:
        raise ValueError(f"{archive}: saved archive hash changed")
    score = t.course_score(task, t.read_predictions(archive, task, ids, truth), truth)
    if not math.isclose(score, reported_score, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{archive}: course score differs from recorded score")
    return score


def compare(task, ids, truth):
    previous, partial, current = FULL_REFERENCE / task, DEV_REFERENCE / task, HERE / task
    old = t.read_json(previous / "独立复评.json")
    dev = t.read_json(partial / "验证集复评.json")
    refit = t.read_json(current / "验证集复评.json")
    done = t.read_json(current / "训练完成.json")
    history = t.read_json(current / "逐轮记录.json")
    epochs, _ = FIXED[task]
    if (any(item["images"] != 315 for item in (old, dev, refit))
            or any(item["metrics_sha256"] != t.digest(t.COURSE / "metrics.py") for item in (old, dev, refit))
            or dev["ordered_ids_sha256"] != t.VAL_SHA or refit["ordered_ids_sha256"] != t.VAL_SHA
            or dev["epoch"] != epochs or refit["epoch"] != epochs or len(history) != epochs
            or not refit["strict_reload"] or done["final_sha256"] != t.digest(current / "final.pth")
            or refit["weight_sha256"] != done["final_sha256"]
            or done["last_sha256"] != t.digest(current / "last.pth")):
        raise ValueError(f"{task}: bad provenance or fixed duration")
    full_select = checked_score(previous, "逐图预测.zip", old["predictions_sha256"], old["score"], task, ids, truth)
    dev_select = checked_score(partial, "验证集逐图预测.zip", dev["archive_sha256"], dev["validation_score"], task, ids, truth)
    fixed = checked_score(current, "验证集逐图预测.zip", refit["archive_sha256"], refit["validation_score"], task, ids, truth)
    return {"task": task, "epochs": [old["epoch"], dev["epoch"], refit["epoch"]], "scores": [full_select, dev_select, fixed],
            "updates": sum(row["updates"] for row in history),
            "runtime_minutes": sum(row["train_seconds"] for row in history) / 60,
            "final_sha256": refit["weight_sha256"]}


def main():
    _, ids, _ = audit()
    labels, masks = t.load_truth(t.COURSE_ROOT, ids)
    rows = [compare("classification", ids, labels), compare("segmentation", ids, masks)]
    with (HERE / "三版验证集对比.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "metric", "validation_images", "epochs_full_selection_dev_selection_refit",
                         "prior_full_315_selection_pct", "prior_1057_dev_selection_pct", "current_refit_pct",
                         "refit_vs_prior_full_pp", "refit_vs_prior_dev_pp", "refit_updates", "refit_weight_sha256"))
        for row, metric in zip(rows, ("Macro-F1", "mIoU"), strict=True):
            full, partial, final = row["scores"]
            writer.writerow((row["task"], metric, len(ids), "/".join(map(str, row["epochs"])),
                             f"{100 * full:.6f}", f"{100 * partial:.6f}", f"{100 * final:.6f}",
                             f"{100 * (final-full):+.6f}", f"{100 * (final-partial):+.6f}",
                             row["updates"], row["final_sha256"]))
    lines = [
        "# 两位 VOC 教师的固定轮次全量重训",
        "",
        "从原官方骨干和种子 42 随机初始化的课程任务头出发，两位教师各用 1,258 张训练图。分类固定 14 轮，分割固定 36 轮，沿用上次的 40／50 轮余弦学习率日程。每位教师直接取末轮权重，在相同的 315 张课设验证图上以 FP32 复评。",
        "",
        "| 教师 | 指标 | 此前全量训练、315 图选模 | 1,057 图训练、201 图选模 | 本次全量固定轮数 | 较此前全量（百分点） | 较 1,057 图版本（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row, name, metric in zip(rows, ("ConvNeXt V2-Large", "SegFormer-B4"), ("Macro-F1", "mIoU"), strict=True):
        full, partial, final = row["scores"]
        lines.append(f"| {name} | {metric} | {100 * full:.4f}% | {100 * partial:.4f}% | "
                     f"**{100 * final:.4f}%** | {100 * (final-full):+.4f} | {100 * (final-partial):+.4f} |")
    lines += [
        "",
        "三版分数均从各自的 315 张逐图预测用同一课程指标复算。此前全量版曾在这 315 张图上选轮。本次和 1,057 张版使用同样的选定轮数，训练图数与优化器更新步数同时发生变化。",
        "",
        "| 教师 | 固定轮次 | 更新次数 | 纯训练分钟数 |",
        "|---|---:|---:|---:|",
    ]
    for row, name in zip(rows, ("ConvNeXt V2-Large", "SegFormer-B4"), strict=True):
        lines.append(f"| {name} | {row['epochs'][-1]} | {row['updates']} | {row['runtime_minutes']:.1f} |")
    (HERE / "实验报告.md").write_bytes(("\n".join(lines) + "\n").encode())
    paths = sorted(path for path in HERE.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
                   and "__pycache__" not in path.parts and not path.name.endswith(".partial"))
    (HERE / "SHA256SUMS").write_bytes("".join(
        f"{t.digest(path)}  {path.relative_to(HERE).as_posix()}\n" for path in paths
    ).encode())
    print("Three versions rescored successfully on the same 315 validation images.", flush=True)


if __name__ == "__main__":
    main()
