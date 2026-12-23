"""Summarize the two completed 201-image development evaluations."""

import csv
import math
from pathlib import Path

from teacher_data import digest, read_json
from voc_heads.geometry import VOC_CLASSES

ROOT = Path(__file__).resolve().parent / "outputs"


def main():
    summary, per_class = [], []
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
    print("Both 201-image development runs verified. Read outputs/单任务分数.csv", flush=True)


if __name__ == "__main__":
    main()
