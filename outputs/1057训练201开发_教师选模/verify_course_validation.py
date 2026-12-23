"""Score the two fixed dev-selected teachers on the original 315 course images."""

import csv
import gc

import numpy as np
import torch

import train_teacher as t
from teacher_data import COURSE_VAL_SHA, VOC_CLASSES, checked_ids, load_labels


def verify_task(task, ids, labels):
    run = t.HERE / task
    verified = t.read_json(run / "独立复评.json")
    complete = t.read_json(run / "训练完成.json")
    best = run / "best.pth"
    checksum = t.digest(best)
    if (verified["images"] != 201 or not verified["strict_reload"]
            or checksum != verified["weight_sha256"] or checksum != complete["best_sha256"]):
        raise ValueError(f"{task}: validation requires the verified development winner")
    checkpoint = torch.load(best, map_location="cpu", weights_only=True, mmap=True)
    config = checkpoint["configuration"]
    if (checkpoint["epoch"] != verified["epoch"] or checkpoint["score"] != verified["score"]
            or config["task"] != task or config["validation_ids_sha256"] != t.VAL_SHA):
        raise ValueError(f"{task}: development metadata mismatch")
    data = t.CachedViews(t.COURSE_ROOT, ids, labels, task, training=False)
    truth = []
    archive = t.COURSE_ROOT / "INIT-KD_ep29_native" / "ground_truth_npz"
    key = "class_labels" if task == "classification" else "mask"
    for image_id, local_truth in zip(ids, data.targets, strict=True):
        with np.load(archive / f"{image_id}.npz", allow_pickle=False) as record:
            target = record[key]
        if not np.array_equal(target, local_truth):
            raise ValueError(f"{image_id}: course validation truth changed")
        truth.append(target)
    model = t.build_teacher(task, config["architecture"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model = t.activate_device(model)
    predictions = t.predict(model, data, config["validation_batch"])
    destination = run / "验证集逐图预测.zip"
    t.write_predictions(destination, task, ids, predictions)
    values = t.read_predictions(destination, task, ids, truth)
    result = t.course_score(task, values, truth)
    if result != t.course_score(task, predictions, truth):
        raise ValueError(f"{task}: independent archive replay mismatch")
    if task == "classification":
        truth = np.stack(truth)
        present = np.stack(values) >= .5
        tp = (present & (truth == 1)).sum(axis=0)
        fp = (present & (truth == -1)).sum(axis=0)
        fn = (~present & (truth == 1)).sum(axis=0)
        scores = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        classes = VOC_CLASSES
    else:
        matrix = t.confusion_matrix(values, truth, num_classes=21, ignore=255)
        union = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
        scores = matrix.diagonal() / np.maximum(union, 1)
        classes = ("background", *VOC_CLASSES)
    if abs(float(np.mean(scores)) - result) > 1e-12:
        raise ValueError(f"{task}: class-wise validation scores differ")
    reference = t.read_json(t.HERE.parent / "IK29同划分_单任务教师微调" / task / "独立复评.json")
    if reference["images"] != 315 or not reference["strict_reload"] or reference["metrics_sha256"] != verified["metrics_sha256"]:
        raise ValueError(f"{task}: historical full-training reference is unverified")
    proof = {"task": task, "epoch": checkpoint["epoch"], "images": len(ids), "dev_score": verified["score"],
             "validation_score": result, "historical_1258_train_315_selection_score": reference["score"],
             "ordered_ids_sha256": COURSE_VAL_SHA, "weight_sha256": checksum,
             "historical_weight_sha256": reference["weight_sha256"], "metrics_sha256": verified["metrics_sha256"],
             "archive_sha256": t.digest(destination), "per_class_score": dict(zip(classes, scores.tolist(), strict=True))}
    t.save_json(run / "验证集复评.json", proof)
    print(f"{task} selected epoch {proof['epoch']}: dev {100*proof['dev_score']:.6f}%, "
          f"course validation {100*result:.6f}%", flush=True)
    return proof


def main():
    t.configure_runtime()
    ids = checked_ids(t.HERE / "inputs/course_validation_ids.txt", 315, COURSE_VAL_SHA)
    train, dev, _ = t.audit_split(t.COURSE_ROOT)
    if set(ids) & set(train + dev):
        raise ValueError("Course validation overlaps teacher training or development")
    labels = load_labels(t.COURSE_ROOT, ids)
    rows = []
    for task in ("classification", "segmentation"):
        rows.append(verify_task(task, ids, labels))
        gc.collect()
        torch.cuda.empty_cache()
    with (t.HERE / "验证集分数.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "metric", "images", "selected_epoch", "dev_pct", "validation_pct",
                         "historical_1258_train_315_selection_pct", "delta_pp", "sha256"))
        for item, metric in zip(rows, ("Macro-F1", "mIoU"), strict=True):
            current, prior = item["validation_score"], item["historical_1258_train_315_selection_score"]
            writer.writerow((item["task"], metric, item["images"], item["epoch"], f"{100 * item['dev_score']:.6f}",
                             f"{100 * current:.6f}", f"{100 * prior:.6f}", f"{100 * (current-prior):+.6f}",
                             item["weight_sha256"]))


if __name__ == "__main__":
    main()
