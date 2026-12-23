"""Fit, reload and score two standalone VOC teachers on the supplied 1057/201 split."""

import argparse
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from teacher_data import (
    COURSE, COURSE_ROOT, HERE, TRAIN_SHA, VAL_SHA, CachedViews,
    audit_split, digest, encode_ids, load_truth, read_json, save_json,
)

from metrics import confusion_matrix, macro_f1, mean_iou
from voc_heads.classification import ClassificationHead
from voc_heads.segmentation import SegmentationHead

META = HERE / "weights/convnextv2_large_22k_384_ema.pt"
SEG = HERE / "weights/segformer_b4"
OFFICIAL = HERE / "inputs/official.json"
CONVNEXT = "convnextv2_large.fcmae_ft_in22k_in1k_384"
SEED = 42
HEAD_LR, BODY_LR = 2e-4, 2e-5
WARMUP = 3
PATIENCE = 8
MIN_EPOCH = 15
TASKS = {"classification": (16, 40), "segmentation": (8, 50)}


class Teacher(nn.Module):
    def __init__(self, task, backbone, head):
        super().__init__()
        self.task = task
        self.backbone = backbone
        self.head = head

    def forward(self, inputs, geometry):
        if self.task == "classification":
            return self.head(self.backbone(inputs), geometry)
        stages = self.backbone(pixel_values=inputs, output_hidden_states=True, return_dict=True).hidden_states
        return self.head(stages)

    def late_modules(self):
        if self.task == "classification":
            return tuple(self.backbone[1][2:])
        encoder = self.backbone.encoder
        return tuple(layer for modules in (encoder.patch_embeddings, encoder.block, encoder.layer_norm)
                     for layer in modules[2:])

    def enable_updates(self, late):
        self.train()
        self.backbone.eval().requires_grad_(False)
        self.head.train().requires_grad_(True)
        if late:
            for layer in self.late_modules():
                layer.train().requires_grad_(True)


def build_teacher(task, architecture, pretrained=False):
    if task == "classification":
        import timm
        from timm.models.convnext import checkpoint_filter_fn

        official = timm.create_model(CONVNEXT, pretrained=False)
        if pretrained:
            state = torch.load(META, map_location="cpu", weights_only=True, mmap=True)["model"]
            if tuple(state["head.weight"].shape) != (1000, 1536):
                raise ValueError("Unexpected Meta official classification checkpoint")
            official.load_state_dict(checkpoint_filter_fn(state, official), strict=True)
        backbone = nn.Sequential(official.stem, official.stages)
        head = ClassificationHead()
        head.classifier = nn.Linear(1536, 20)
    else:
        from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerModel

        if pretrained:
            official, info = SegformerForSemanticSegmentation.from_pretrained(
                SEG, local_files_only=True, use_safetensors=False, output_loading_info=True,
            )
            if official.decode_head.classifier.out_channels != 150 or any(info.values()):
                raise ValueError(f"Unexpected NVIDIA official loading result: {info}")
            backbone = official.segformer
        else:
            backbone = SegformerModel(SegformerConfig.from_dict(architecture))
        if backbone.config.hidden_sizes != [64, 128, 320, 512] or not backbone.config.reshape_last_stage:
            raise ValueError("The four MiT-B4 encoder maps must be NCHW")
        head = SegmentationHead()
        head.projections = nn.ModuleList(nn.Conv2d(channels, 128, 1) for channels in (64, 128, 320, 512))
    return Teacher(task, backbone, head)


def activate_device(model):
    if model.task == "classification":
        return model.to(device="cuda", memory_format=torch.channels_last)
    return model.cuda()


def configure_runtime():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def official_configuration(task):
    documented = read_json(OFFICIAL)
    source = documented["models"][task]
    weights = META if task == "classification" else SEG / "pytorch_model.bin"
    if digest(weights) != source["weight_sha256"] or digest(COURSE / "metrics.py") != documented["metrics_sha256"]:
        raise ValueError("Official weights or course scoring code changed")
    if task == "segmentation":
        if digest(SEG / "config.json") != source["config_sha256"]:
            raise ValueError("SegFormer configuration changed")
        architecture = read_json(SEG / "config.json")
    else:
        architecture = {"name": CONVNEXT}
    return {**source, "path": str(weights)}, architecture


def group_indices(indices, effective, physical):
    for begin in range(0, len(indices), effective):
        block = indices[begin:begin + effective]
        yield [block[i:i + physical] for i in range(0, len(block), physical)]


def optimizer_for(model):
    head = list(model.head.parameters())
    late = [param for layer in model.late_modules() for param in layer.parameters()]
    return torch.optim.AdamW([{"params": head, "lr": HEAD_LR}, {"params": late, "lr": BODY_LR}],
                             weight_decay=.01, fused=True)


def learning_rates(optimizer, epoch, limit):
    fraction = max(epoch - WARMUP - 1, 0) / (limit - WARMUP - 1)
    factor = .1 + .9 * (1 + math.cos(math.pi * fraction)) / 2
    rates = [HEAD_LR * factor, BODY_LR * factor if epoch > WARMUP else 0.]
    for group, rate in zip(optimizer.param_groups, rates, strict=True):
        group["lr"] = rate
    return rates


def make_scaler(precision):
    return torch.amp.GradScaler("cuda", init_scale=1024., enabled=precision == "fp16")


def update(model, optimizer, data, groups, flips, scaler):
    valid = sum(int(data.valid[indices].sum()) for indices in groups)
    if valid == 0:
        raise ValueError("A training batch has no supervised targets")
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")
    for indices in groups:
        pixels, targets, geometry = data.batch(indices, flips[indices], "cuda", model.task)
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(pixels, geometry)
        if model.task == "classification":
            loss = model.head.loss(logits, targets)
        else:
            loss = model.head.loss(logits, targets, geometry)
        weighted = loss * (int(data.valid[indices].sum()) / valid)
        scaler.scale(weighted).backward()
        total.add_(weighted.detach())
    initial_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return total, valid, scaler.get_scale() >= initial_scale


def state_sha(items):
    result = hashlib.sha256()
    for name, value in items:
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().data)
    return result.hexdigest()


def check_updates(model, data, init_state, batch, precision):
    events = []
    groups = list(group_indices(np.arange(batch * 2), batch, batch))
    flips = np.zeros(len(data.ids), dtype=bool)
    for late in (False, True):
        model.load_state_dict(init_state, strict=True)
        model.enable_updates(late)
        optimizer = optimizer_for(model)
        locked = [(name, p) for name, p in model.named_parameters() if not p.requires_grad]
        movable = [(name, p) for name, p in model.backbone.named_parameters() if p.requires_grad]
        before_locked, before_head = state_sha(locked), state_sha(model.head.named_parameters())
        before_body = state_sha(movable)
        scaler = make_scaler(precision)
        for _ in range(8):
            loss, _, stepped = update(model, optimizer, data, groups[0], flips, scaler)
            if stepped:
                break
        if not stepped:
            raise ValueError("No finite update during freeze/unfreeze check")
        grad_live = any(p.grad is not None and torch.count_nonzero(p.grad).item() for _, p in movable)
        body_changed = before_body != state_sha(movable)
        with torch.no_grad():
            images, _, geometry = data.batch(groups[1][0], flips[groups[1][0]], "cuda", model.task)
            output = model(images, geometry)
        expected = (batch, 20) if model.task == "classification" else (batch, 21, 128, 128)
        if (tuple(output.shape) != expected or not torch.isfinite(output).all().item()
                or not math.isfinite(loss.item()) or before_locked != state_sha(locked)
                or any(p.grad is not None for _, p in locked)
                or before_head == state_sha(model.head.named_parameters()) or body_changed != late or grad_live != late):
            raise ValueError(f"{model.task} stage {late}: weight update or output verification failed")
        events.append({"unfrozen_late_stages": late, "frozen_weights_unchanged": True, "head_changed": True,
                       "late_weights_changed": body_changed, "late_gradient_nonzero": grad_live,
                       "shape": list(output.shape), "test_loss": loss.item()})
        model.zero_grad(set_to_none=True)
    model.load_state_dict(init_state, strict=True)
    return events


def benchmark_candidate(model, data, physical, effective, precision):
    model.enable_updates(True)
    optimizer = optimizer_for(model)
    scaler = make_scaler(precision)
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(data.ids))[:6 * effective]
    flips = rng.random(len(data.ids)) < .5
    groups = list(group_indices(indices, effective, physical))
    for block in groups[:2]:
        update(model, optimizer, data, block, flips, scaler)
    torch.cuda.synchronize()
    clock = time.perf_counter()
    outcomes = [update(model, optimizer, data, block, flips, scaler) for block in groups[2:]]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - clock
    finite = all(math.isfinite(result.item()) and stepped for result, _, stepped in outcomes)
    free, _ = torch.cuda.mem_get_info()
    return {"precision": precision, "physical_batch": physical, "images_per_second": 4 * effective / elapsed,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "free_bytes_after": free,
            "eligible": finite and free >= 512 * 1024**2}


def choose_batch(model, data, init_state, effective):
    candidates = []
    for precision in ("fp16", "fp32"):
        for physical in (8, 4, 2, 1):
            model.load_state_dict(init_state, strict=True)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                row = benchmark_candidate(model, data, physical, effective, precision)
            except torch.OutOfMemoryError:
                row = {"precision": precision, "physical_batch": physical, "eligible": False, "error": "CUDA out of memory"}
            candidates.append(row)
            print(f"{model.task} profile {json_line(row)}", flush=True)
        suitable = [row for row in candidates if row["eligible"]]
        if suitable:
            chosen = max(suitable, key=lambda row: row["images_per_second"])["physical_batch"]
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            return chosen, precision, candidates
    raise RuntimeError(f"No {model.task} batch achieved stable updates with GPU memory headroom")


def restore_mask(logits, size):
    return F.interpolate(logits[None].float(), size=size, mode="bilinear",
                         align_corners=False)[0].argmax(dim=0).to(torch.uint8)


@torch.inference_mode()
def predict(model, data, batch):
    model.eval()
    outputs = []
    for begin in range(0, len(data.ids), batch):
        indices = np.arange(begin, min(begin + batch, len(data.ids)))
        images, _, geometry = data.batch(indices, np.zeros(len(indices), dtype=bool), "cuda", model.task, targets=False)
        logits = model(images, geometry).float()
        if model.task == "classification":
            outputs.extend(logits.sigmoid().cpu().numpy())
        else:
            outputs.extend(restore_mask(logit, data.original_sizes[i]).cpu().numpy()
                           for logit, i in zip(logits, indices, strict=True))
    return outputs


def course_score(task, prediction, truth):
    if task == "classification":
        return macro_f1(np.asarray(prediction), np.asarray(truth), threshold=.50)
    score, _ = mean_iou(prediction, truth, num_classes=21, ignore=255)
    return score


def train_epoch(model, data, optimizer, epoch, effective, physical, scaler):
    rng = np.random.default_rng(np.random.SeedSequence((SEED, epoch)))
    order = rng.permutation(len(data.ids))
    flips = rng.random(len(data.ids)) < .5
    sum_loss = torch.zeros((), device="cuda")
    valid_count, successes = 0, 0
    for block in group_indices(order, effective, physical):
        loss, valid, stepped = update(model, optimizer, data, block, flips, scaler)
        successes += int(stepped)
        sum_loss.add_(loss * valid)
        valid_count += valid
    result = (sum_loss / valid_count).item()
    if not math.isfinite(result) or not successes:
        raise ValueError(f"No valid training epoch at {epoch}")
    return result, math.ceil(len(data.ids) / effective), int(flips.sum()), successes


def atomic_checkpoint(path, contents):
    pending = path.with_suffix(".partial")
    torch.save(contents, pending)
    pending.replace(path)


def best_export(path, model, config, row):
    atomic_checkpoint(path, {"model": model.state_dict(), "configuration": config,
                             "epoch": row["epoch"], "score": row["score"]})


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def train(task, root, output):
    configure_runtime()
    run = output / task
    run.mkdir(parents=True, exist_ok=True)
    train_ids, val_ids, labels = audit_split(root, output if not (output / "数据核验.json").exists() else None)
    source, architecture = official_configuration(task)
    effective, epoch_limit = TASKS[task]
    config = {"task": task, "architecture": architecture, "official": source, "seed": SEED, "warmup": WARMUP,
              "effective_batch": effective, "epoch_limit": epoch_limit, "min_early_stop_epoch": MIN_EPOCH,
              "patience": PATIENCE, "weight_decay": .01, "head_lr": HEAD_LR, "late_backbone_lr": BODY_LR,
              "validation_batch": 4, "validation_precision": "FP32",
              "gpu": torch.cuda.get_device_name(), "pytorch": str(torch.__version__), "train_ids_sha256": TRAIN_SHA,
              "validation_ids_sha256": VAL_SHA, "size": 384 if task == "classification" else 512}
    last_path, best_path = run / "last.pth", run / "best.pth"
    previous = torch.load(last_path, map_location="cpu", weights_only=True, mmap=True) if last_path.exists() else None
    resume_finished = bool(previous and previous["finished"])
    if previous:
        saved = previous["configuration"]
        if any(saved[key] != value for key, value in config.items()):
            raise ValueError("Refusing to resume a different training or scoring configuration")
        config = saved
        if resume_finished and best_path.exists() and (run / "训练完成.json").exists():
            print(f"{task} already finished", flush=True)
            return
    print(f"{task} loading {len(train_ids)} train and {len(val_ids)} validation views", flush=True)
    training = CachedViews(root, train_ids, labels, task, training=True)
    validation = CachedViews(root, val_ids, labels, task, training=False)
    model = build_teacher(task, architecture, pretrained=previous is None)
    if previous:
        model.load_state_dict(previous["model"], strict=True)
        model = activate_device(model)
        optimizer = optimizer_for(model)
        optimizer.load_state_dict(previous["optimizer"])
        scaler = make_scaler(config["train_precision"])
        scaler.load_state_dict(previous["scaler"])
        if "rng_state" in previous:
            torch.set_rng_state(previous["rng_state"]["cpu"])
            torch.cuda.set_rng_state(previous["rng_state"]["cuda"])
        physical, history = config["physical_batch"], previous["history"]
        if not best_path.exists() or torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)["epoch"] != previous["best_epoch"]:
            if history[-1]["epoch"] != previous["best_epoch"]:
                raise ValueError("The best checkpoint is missing or inconsistent with the training history")
            best_export(best_path, model, config, history[-1])
        del previous
    else:
        init_state = model.state_dict()
        model = activate_device(model)
        physical, precision, profiles = choose_batch(model, training, init_state, effective)
        settings = check_updates(model, training, init_state, min(physical, 2), precision)
        del init_state
        torch.manual_seed(SEED)
        config["physical_batch"] = physical
        config["train_precision"] = precision
        scaler = make_scaler(precision)
        save_json(run / "预检.json", {"profiles": profiles, "checks": settings, "chosen": physical})
        save_json(run / "配置.json", config)
        optimizer, history = optimizer_for(model), []
    best = max(history, key=lambda row: row["score"]) if history else None
    remaining = () if resume_finished else range(len(history) + 1, epoch_limit + 1)
    for epoch in remaining:
        started = time.perf_counter()
        model.enable_updates(epoch > WARMUP)
        rates = learning_rates(optimizer, epoch, epoch_limit)
        torch.cuda.reset_peak_memory_stats()
        loss, steps, flips, successes = train_epoch(model, training, optimizer, epoch, effective, physical, scaler)
        train_seconds, peak = time.perf_counter() - started, torch.cuda.max_memory_allocated()
        optimizer.zero_grad(set_to_none=True)
        predictions = predict(model, validation, config["validation_batch"])
        score = course_score(task, predictions, validation.targets)
        row = {"epoch": epoch, "train_images": len(train_ids), "flips": flips, "updates": steps,
               "loss": loss, "score": score, "lr": rates, "train_seconds": train_seconds,
               "successful_updates": successes, "amp_skipped_updates": steps-successes,
               "validation_seconds": time.perf_counter() - started - train_seconds,
               "peak_allocated_bytes": peak}
        improved = best is None or score > best["score"]
        if improved:
            best = row
        history.append(row)
        finished = epoch == epoch_limit or (epoch >= MIN_EPOCH and epoch - best["epoch"] >= PATIENCE)
        atomic_checkpoint(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "configuration": config, "history": history, "best_epoch": best["epoch"],
                                      "scaler": scaler.state_dict(),
                                      "rng_state": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
                                      "finished": finished})
        if improved:
            best_export(best_path, model, config, row)
        save_json(run / "逐轮记录.json", history)
        print(f"{task} epoch {epoch} score {100 * score:.4f}% loss {loss:.5f} "
              f"train {train_seconds:.1f}s val {row['validation_seconds']:.1f}s best {best['epoch']}", flush=True)
        if finished:
            break
    save_json(run / "训练完成.json", {"best_epoch": best["epoch"], "best_score": best["score"],
                                    "epochs_run": len(history), "best_sha256": digest(best_path),
                                    "last_sha256": digest(last_path), "training_images": len(train_ids),
                                    "validation_images": len(val_ids)})


def write_predictions(path, task, ids, predictions):
    temp = path.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("ids.txt"), encode_ids(ids), compress_type=zipfile.ZIP_DEFLATED)
        for image_id, output in zip(ids, predictions, strict=True):
            buffer = io.BytesIO()
            if task == "classification":
                np.savez(buffer, probabilities=output, present=output >= .50)
                filename = f"{image_id}.npz"
            else:
                Image.fromarray(output).save(buffer, "PNG")
                filename = f"{image_id}.png"
            archive.writestr(zipfile.ZipInfo(filename), buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    temp.replace(path)


def read_predictions(path, task, ids, ground_truth):
    results = []
    extension = "npz" if task == "classification" else "png"
    expected_names = {"ids.txt", *(f"{i}.{extension}" for i in ids)}
    with zipfile.ZipFile(path) as archive:
        if (archive.testzip() is not None or set(archive.namelist()) != expected_names
                or archive.read("ids.txt") != encode_ids(ids)):
            raise ValueError("Prediction archive has unexpected or corrupted records")
        for image_id, expected in zip(ids, ground_truth, strict=True):
            stream = io.BytesIO(archive.read(f"{image_id}.{extension}"))
            if task == "classification":
                with np.load(stream, allow_pickle=False) as record:
                    result = record["probabilities"]
                    if not np.array_equal(record["present"], result >= .50):
                        raise ValueError(f"Classification threshold disagrees on {image_id}")
                if not np.isfinite(result).all() or not ((result >= 0) & (result <= 1)).all():
                    raise ValueError(f"Invalid probabilities on {image_id}")
            else:
                with Image.open(stream) as image:
                    result = np.asarray(image).copy()
                if not (result <= 20).all() or result.dtype != np.uint8:
                    raise ValueError(f"Invalid VOC mask on {image_id}")
            if result.shape != expected.shape:
                raise ValueError(f"Prediction dimensions disagree on {image_id}")
            results.append(result)
    return results


def verify(task, root, output):
    configure_runtime()
    run = output / task
    path = run / "best.pth"
    completion = read_json(run / "训练完成.json")
    weight_sha = digest(path)
    if completion["best_sha256"] != weight_sha:
        raise ValueError("Best weight was changed after training")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = saved["configuration"]
    if config["task"] != task or config["validation_ids_sha256"] != VAL_SHA:
        raise ValueError("Teacher and validation configuration mismatch")
    _, ids, labels = audit_split(root)
    data = CachedViews(root, ids, labels, task, training=False)
    model = build_teacher(task, config["architecture"])
    model.load_state_dict(saved["model"], strict=True)
    model = activate_device(model)
    prediction = predict(model, data, config["validation_batch"])
    archive_path = run / "逐图预测.zip"
    write_predictions(archive_path, task, ids, prediction)
    labels_gt, masks_gt = load_truth(root, ids)
    truth = labels_gt if task == "classification" else masks_gt
    values = read_predictions(archive_path, task, ids, truth)
    score = course_score(task, values, truth)
    if not math.isclose(score, saved["score"], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Independent {task} replay differs: {score} versus {saved['score']}")
    if task == "classification":
        predicted = np.stack(values) >= .50
        tp = (predicted & (truth == 1)).sum(axis=0)
        fp = (predicted & (truth == -1)).sum(axis=0)
        fn = (~predicted & (truth == 1)).sum(axis=0)
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        detail = {"scores": f1.tolist(), "tp": tp.tolist(), "fp": fp.tolist(), "fn": fn.tolist()}
    else:
        matrix = confusion_matrix(values, truth, num_classes=21, ignore=255)
        denominator = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
        detail = {"scores": (matrix.diagonal() / np.maximum(denominator, 1)).tolist(),
                  "confusion_matrix": matrix.tolist()}
    if not math.isclose(float(np.mean(detail["scores"])), score, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Per-class metrics do not reproduce the full course score")
    save_json(run / "独立复评.json", {"task": task, "epoch": saved["epoch"], "images": len(ids), "score": score,
                                    "strict_reload": True, "weight_sha256": weight_sha,
                                    "metrics_sha256": digest(COURSE / "metrics.py"),
                                    "predictions_sha256": digest(archive_path), "details": detail})
    print(f"Verified {task}: epoch {saved['epoch']}, {len(ids)} images, {100 * score:.6f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "train", "verify"))
    parser.add_argument("--task", choices=tuple(TASKS))
    parser.add_argument("--course-root", type=Path, default=COURSE_ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    if args.mode == "audit":
        audit_split(args.course_root, args.output)
    elif not args.task:
        parser.error("--task is required for training or validation")
    else:
        (train if args.mode == "train" else verify)(args.task, args.course_root, args.output)


if __name__ == "__main__":
    main()
