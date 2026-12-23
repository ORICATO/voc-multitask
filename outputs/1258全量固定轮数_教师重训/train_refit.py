"""Refit VOC teachers for the development-selected epoch counts."""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FULL_REFERENCE = HERE.parent / "IK29同划分_单任务教师微调"
DEV_REFERENCE = HERE.parent / "1057训练201开发_教师选模"
sys.path.insert(0, str(FULL_REFERENCE))
import train_teacher as t
from teacher_data import VOC_CLASSES, read_ids

FIXED = {"classification": (14, 4), "segmentation": (36, 8)}


def audit(destination=None):
    train, val, labels = t.audit_split(t.COURSE_ROOT, destination)
    dev_train = read_ids(DEV_REFERENCE / "train_ids.txt")
    dev = read_ids(DEV_REFERENCE / "development_ids.txt")
    if len(dev_train) != 1057 or len(dev) != 201 or set(dev_train) & set(dev) or set(dev_train + dev) != set(train):
        raise ValueError("The fixed full training roster differs from the union of the development experiment")
    return train, val, labels


def selection(task, epochs):
    folder = DEV_REFERENCE / task
    verified = t.read_json(folder / "独立复评.json")
    complete = t.read_json(folder / "训练完成.json")
    history = t.read_json(folder / "逐轮记录.json")
    if (verified["images"] != 201 or not verified["strict_reload"] or verified["epoch"] != epochs
            or complete["best_epoch"] != epochs or max(history, key=lambda row: row["score"])["epoch"] != epochs
            or verified["weight_sha256"] != complete["best_sha256"]):
        raise ValueError(f"{task}: the requested duration disagrees with the verified development run")
    return {"selected_epoch": epochs, "dev_score": verified["score"], "dev_weight_sha256": verified["weight_sha256"]}


def train(task):
    t.configure_runtime()
    run = HERE / task
    run.mkdir(parents=True, exist_ok=True)
    ids, _, labels = audit()
    official, architecture = t.official_configuration(task)
    epochs, physical = FIXED[task]
    effective, schedule_limit = t.TASKS[task]
    config = {"task": task, "architecture": architecture, "official": official,
              "duration_from_development": selection(task, epochs), "fixed_epochs": epochs,
              "lr_schedule_horizon_epochs": schedule_limit, "physical_batch": physical, "effective_batch": effective,
              "seed": t.SEED, "head_lr": t.HEAD_LR, "late_backbone_lr": t.BODY_LR, "weight_decay": .01,
              "frozen_epochs": t.WARMUP, "validation_batch": 4, "train_precision": "BF16 autocast",
              "validation_precision": "FP32", "pytorch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
              "train_ids_sha256": t.TRAIN_SHA, "validation_ids_sha256": t.VAL_SHA}
    last_path, final_path = run / "last.pth", run / "final.pth"
    previous = torch.load(last_path, map_location="cpu", weights_only=True, mmap=True) if last_path.exists() else None
    if previous and previous["configuration"] != config:
        raise ValueError("Recovery checkpoint has a different refit configuration")
    if previous and len(previous["history"]) == epochs and final_path.exists() and (run / "训练完成.json").exists():
        return
    model = t.build_teacher(task, architecture, pretrained=previous is None)
    history = []
    if previous:
        model.load_state_dict(previous["model"], strict=True)
        history = previous["history"]
        init_hash = previous["initial_state_sha256"]
        model = t.activate_device(model)
        optimizer = t.optimizer_for(model)
        optimizer.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["rng_state"]["cpu"])
        torch.cuda.set_rng_state(previous["rng_state"]["cuda"])
        del previous
    else:
        initial = model.state_dict()
        init_hash = t.state_sha(initial.items())
        model = t.activate_device(model)
        probe = t.CachedViews(t.COURSE_ROOT, ids[:2 * physical], labels, task, training=True)
        t.save_json(run / "预检.json", {"initial_state_sha256": init_hash, "checks": t.check_updates(model, probe, initial, physical)})
        del initial, probe
        torch.manual_seed(t.SEED)
        optimizer = t.optimizer_for(model)
        t.save_json(run / "配置.json", config)
        print(f"{task}: official initialization and BF16 update checks passed; fixed {epochs} epochs", flush=True)
    if len(history) > epochs:
        raise ValueError("Recovery checkpoint exceeds the fixed duration")
    if len(history) < epochs:
        data = t.CachedViews(t.COURSE_ROOT, ids, labels, task, training=True)
        for epoch in range(len(history) + 1, epochs + 1):
            begin = time.perf_counter()
            model.enable_updates(epoch > t.WARMUP)
            rates = t.learning_rates(optimizer, epoch, schedule_limit)
            torch.cuda.reset_peak_memory_stats()
            loss, count, flips = t.train_epoch(model, data, optimizer, epoch, effective, physical)
            elapsed = time.perf_counter() - begin
            history.append({"epoch": epoch, "train_images": len(ids), "updates": count, "flips": flips,
                            "loss": loss, "lr": rates, "train_seconds": elapsed,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
            t.atomic_checkpoint(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                           "configuration": config, "history": history, "initial_state_sha256": init_hash,
                                           "rng_state": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}})
            t.save_json(run / "逐轮记录.json", history)
            print(f"{task} epoch {epoch}/{epochs} loss {loss:.5f} updates {count} train {elapsed:.1f}s", flush=True)
    t.atomic_checkpoint(final_path, {"model": model.state_dict(), "configuration": config, "epoch": epochs})
    t.save_json(run / "训练完成.json", {"epochs": len(history), "train_images": len(ids),
                                   "final_sha256": t.digest(final_path), "last_sha256": t.digest(last_path)})


def verify(task):
    t.configure_runtime()
    run = HERE / task
    path = run / "final.pth"
    end = t.read_json(run / "训练完成.json")
    expected_epochs, physical = FIXED[task]
    stamp = t.digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = saved["configuration"]
    effective, schedule_limit = t.TASKS[task]
    history = t.read_json(run / "逐轮记录.json")
    if (stamp != end["final_sha256"] or saved["epoch"] != expected_epochs or end["epochs"] != expected_epochs
            or config["task"] != task or config["train_ids_sha256"] != t.TRAIN_SHA
            or config["validation_ids_sha256"] != t.VAL_SHA or config["physical_batch"] != physical
            or config["lr_schedule_horizon_epochs"] != schedule_limit or len(history) != expected_epochs
            or any(row["epoch"] != i or row["train_images"] != 1258 or row["updates"] != math.ceil(1258 / effective)
                   for i, row in enumerate(history, start=1))):
        raise ValueError(f"{task}: final checkpoint or training history differs from the fixed protocol")
    _, ids, labels = audit()
    data = t.CachedViews(t.COURSE_ROOT, ids, labels, task, training=False)
    target_labels, target_masks = t.load_truth(t.COURSE_ROOT, ids)
    truth = target_labels if task == "classification" else target_masks
    if not all(np.array_equal(a, b) for a, b in zip(data.targets, truth, strict=True)):
        raise ValueError("The local and archived 315-image ground truth differ")
    model = t.build_teacher(task, config["architecture"])
    model.load_state_dict(saved["model"], strict=True)
    model = t.activate_device(model)
    prediction = t.predict(model, data, config["validation_batch"])
    archive = run / "验证集逐图预测.zip"
    t.write_predictions(archive, task, ids, prediction)
    values = t.read_predictions(archive, task, ids, truth)
    result = t.course_score(task, values, truth)
    if result != t.course_score(task, prediction, truth):
        raise ValueError(f"{task}: validation prediction replay disagrees")
    if task == "classification":
        present = np.stack(values) >= .5
        tp = (present & (truth == 1)).sum(axis=0)
        fp = (present & (truth == -1)).sum(axis=0)
        fn = (~present & (truth == 1)).sum(axis=0)
        scores = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        names = VOC_CLASSES
    else:
        matrix = t.confusion_matrix(values, truth, num_classes=21, ignore=255)
        union = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
        scores = matrix.diagonal() / np.maximum(union, 1)
        names = ("background", *VOC_CLASSES)
    if abs(float(np.mean(scores)) - result) > 1e-12:
        raise ValueError(f"{task}: per-class and overall scores differ")
    t.save_json(run / "验证集复评.json", {
        "task": task, "epoch": saved["epoch"], "images": len(ids), "validation_score": result,
        "strict_reload": True, "ordered_ids_sha256": t.VAL_SHA, "weight_sha256": stamp,
        "metrics_sha256": t.digest(t.COURSE / "metrics.py"), "archive_sha256": t.digest(archive),
        "per_class_score": dict(zip(names, scores.tolist(), strict=True)),
    })
    print(f"Verified {task} final epoch {saved['epoch']} on {len(ids)} images at {100*result:.6f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "train", "verify"))
    parser.add_argument("--task", choices=tuple(FIXED))
    args = parser.parse_args()
    if args.mode == "audit":
        audit(HERE)
    elif not args.task:
        parser.error("--task is required")
    else:
        (train if args.mode == "train" else verify)(args.task)


if __name__ == "__main__":
    main()
