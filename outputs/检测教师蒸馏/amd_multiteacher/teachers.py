"""Fit the VOC classification/segmentation teachers and write sparse feature caches."""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler


SEED = 42
CANVAS = 512
WARMUP = 3
SETTINGS = {
    "cls": {"epochs": 40, "effective_batch": 16, "backbone_lr": 5e-5, "head_lr": 3e-4, "decay": .05},
    "seg": {"epochs": 45, "effective_batch": 8, "backbone_lr": 6e-5, "head_lr": 6e-4, "decay": .01},
}
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def checked_split(path, root):
    result = json.loads(path.read_text(encoding="utf-8"))
    keys = ("train", "validation", "teacher_train", "teacher_dev")
    train, val, teacher_train, teacher_dev = (result[k] for k in keys)
    sets = [set(values) for values in (train, val, teacher_train, teacher_dev)]
    expected = (1258, 315, 1058, 200)
    if tuple(map(len, (train, val, teacher_train, teacher_dev))) != expected or tuple(map(len, sets)) != expected:
        raise ValueError("Unexpected or duplicate VOC split IDs")
    if sets[0] & sets[1] or sets[2] & sets[3] or sets[2] | sets[3] != sets[0]:
        raise ValueError("Teacher train/development IDs must partition the student training images")
    ids = (root / "split_trainval.txt").read_text(encoding="utf-8-sig").split()
    if len(ids) != 1573 or set(ids) != sets[0] | sets[1]:
        raise ValueError("VOC trainval manifest does not match the archived experiment split")
    return result


def sample_segmentation_points(mask, grid_shape, token, limit=256):
    """Pick valid stride-cell centers with balanced foreground/background quotas."""
    mask = np.asarray(mask)
    height, width = grid_shape
    if mask.ndim != 2 or min(height, width) <= 0 or mask.shape[0] % height or mask.shape[1] % width:
        raise ValueError("Feature map does not evenly tile the student canvas")
    step_y, step_x = mask.shape[0] // height, mask.shape[1] // width
    classes = mask[step_y // 2::step_y, step_x // 2::step_x].reshape(-1)
    foreground = np.flatnonzero((classes > 0) & (classes < 21))
    background = np.flatnonzero(classes == 0)
    seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    foreground_count = min(len(foreground), max(limit // 2, limit - len(background)))
    background_count = min(len(background), limit - foreground_count)
    fg = rng.choice(foreground, foreground_count, replace=False)
    bg = rng.choice(background, background_count, replace=False)
    return np.sort(np.concatenate((fg, bg))).astype(np.int32)


def save_views(path, task, original, flipped):
    """Persist the agreed two-view cache layout with an atomic rename."""
    if task == "cls":
        features = [np.asarray(view, dtype=np.float16) for view in (original, flipped)]
        if any(view.shape != (1024,) or not np.isfinite(view).all() for view in features):
            raise ValueError("Invalid classification teacher cache vector")
        payload = dict(original=features[0], flip=features[1])
    else:
        payload = {}
        for name, (indices, features) in zip(("original", "flip"), (original, flipped), strict=True):
            indices, features = np.asarray(indices, dtype=np.int32), np.asarray(features, dtype=np.float16)
            if indices.ndim != 1 or features.shape != (len(indices), 128) or not np.isfinite(features).all():
                raise ValueError("Invalid segmentation teacher cache record")
            payload.update({name + "_points": indices, name + "_vectors": features})
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **payload)
    temporary.replace(path)


def segmentation_loss(logits, labels):
    """Lab 5 CE and foreground Dice, with sums and normalization in FP32."""
    logits = F.interpolate(logits.float(), size=labels.shape[-2:], mode="bilinear", align_corners=False)
    valid = labels.ne(255)
    cross_entropy = F.cross_entropy(logits, labels, ignore_index=255, reduction="sum")
    cross_entropy = cross_entropy / valid.sum().clamp_min(1)
    target = labels.masked_fill(~valid, 0).flatten()
    probabilities = logits.softmax(dim=1)
    selected = probabilities.gather(1, target.view_as(labels).unsqueeze(1)).flatten()
    target_count = logits.new_zeros(21).scatter_add_(0, target, valid.flatten().float())
    overlap = logits.new_zeros(21).scatter_add_(0, target, selected * valid.flatten())
    predicted_count = (probabilities * valid.unsqueeze(1)).sum(dim=(0, 2, 3))
    present = target_count[1:] > 0
    dice = 1 - (2 * overlap[1:] + 1e-6) / (target_count[1:] + predicted_count[1:] + 1e-6)
    return cross_entropy + .4 * (dice * present).sum() / present.sum().clamp_min(1)


def batches_for_update(batches, accumulation):
    group = []
    for batch in batches:
        group.append(batch)
        if len(group) == accumulation:
            yield group
            group = []
    if group:
        yield group


def view_tensor(raw, geometry, flip):
    left, top = geometry.pad_xy
    height, width = geometry.resized_size
    output = np.zeros((*geometry.canvas_size, 3), dtype=np.float32)
    output[top:top + height, left:left + width] = (raw[:, ::-1] if flip else raw) / 255.0
    output = (output - MEAN) / STD
    return torch.from_numpy(output.transpose(2, 0, 1).copy())


def mask_canvas(raw, geometry, flip):
    left, top = geometry.pad_xy
    height, width = geometry.resized_size
    result = np.full(geometry.canvas_size, 255, dtype=np.uint8)
    result[top:top + height, left:left + width] = raw[:, ::-1] if flip else raw
    return result


class TeacherViews(Dataset):
    """Course letterbox geometry, loading just the current teacher's label type."""

    def __init__(self, root, ids, task, *, train=False, cache=False):
        self.root = root / "trainval"
        self.ids = tuple(ids)
        self.task = task
        self.train = train
        self.cache = cache
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        if task == "cls" and not cache:
            from data import load_classification

            self.labels = load_classification(root)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        from voc_heads.geometry import ImageGeometry

        image_id = self.ids[index]
        flip = self.train and bool(hashlib.sha256(f"teacher-cls/{self.epoch.item()}/{image_id}".encode()).digest()[0] & 1)
        with Image.open(self.root / "trainval_images" / f"{image_id}.jpg") as source:
            width, height = source.size
            geometry = ImageGeometry.letterbox((height, width), (CANVAS, CANVAS), flipped=flip)
            rh, rw = geometry.resized_size
            pixels = np.asarray(source.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32)
        if self.task == "cls":
            label = None if self.cache else torch.as_tensor(self.labels[image_id], dtype=torch.long)
            masks = None
        else:
            with Image.open(self.root / "trainval_segmentations" / f"{image_id}.png") as source:
                label = None if self.cache else np.asarray(source, dtype=np.uint8).copy()
                if self.cache:
                    transformed = np.asarray(source.resize((rw, rh), Image.Resampling.NEAREST), dtype=np.uint8)
                    masks = [mask_canvas(transformed, geometry, flipped) for flipped in (False, True)]
                else:
                    masks = None
        if self.cache:
            views = [view_tensor(pixels, geometry, flipped) for flipped in (False, True)]
            return image_id, views, geometry, masks
        return image_id, view_tensor(pixels, geometry, flip), geometry, label


class SeededSegmentation(Dataset):
    """Use the Lab 5 crops and photometric augmentation with replayable sample seeds."""

    def __init__(self, root, ids):
        from voc_lab5.voc_data import VocDataset

        self.dataset = VocDataset(root, ids, crop_size=CANVAS)
        self.ids = tuple(ids)
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        state = random.getstate()
        random.seed(f"teacher-seg/{SEED}/{self.epoch.item()}/{self.ids[index]}")
        try:
            return self.dataset[index]
        finally:
            random.setstate(state)


class EpochSampler(Sampler):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator().manual_seed(SEED + int(self.dataset.epoch))
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist())


class ClassificationTeacher(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        from backbone import build_backbone
        from voc_heads.classification import ClassificationHead

        self.backbone = build_backbone(str(pretrained) if pretrained else None, pretrained=pretrained is not None)
        self.head = ClassificationHead()

    def forward(self, image, geometry):
        return self.head(self.backbone(image)[-1], geometry)


def build_teacher(task, pretrained=None):
    if task == "cls":
        return ClassificationTeacher(pretrained)
    from voc_lab5.models import ConvNeXtV2Base

    if pretrained:
        os.environ["VOC_CONVNEXT_WEIGHTS_FILE"] = str(pretrained.resolve())
    return ConvNeXtV2Base(pretrained=pretrained is not None)


def collate_training_classification(rows):
    _, images, geometry, labels = zip(*rows, strict=True)
    return torch.stack(images), torch.stack(labels), geometry


def collate_validation(rows):
    ids, images, geometry, labels = zip(*rows, strict=True)
    return ids, torch.stack(images), geometry, labels


def collate_cache(rows):
    ids, pairs, geometry, masks = zip(*rows, strict=True)
    views = [torch.stack([images[view] for images in pairs]) for view in (0, 1)]
    return ids, views, geometry, masks


def build_loader(dataset, args, device, collate=None, sampler=None):
    options = dict(batch_size=args.batch, num_workers=args.workers, collate_fn=collate,
                   sampler=sampler, pin_memory=device.type == "cuda")
    if args.workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **options)


def build_optimizer(model, config):
    backbone = {id(parameter) for parameter in model.backbone.parameters()}
    groups = {}
    for parameter in model.parameters():
        rate = config["backbone_lr"] if id(parameter) in backbone else config["head_lr"]
        decay = config["decay"] if parameter.ndim > 1 else 0
        groups.setdefault((rate, decay), []).append(parameter)
    return torch.optim.AdamW([
        {"params": parameters, "lr": rate, "initial_lr": rate, "weight_decay": decay}
        for (rate, decay), parameters in groups.items()
    ])


def schedule(epoch_progress, epochs):
    if epoch_progress < WARMUP:
        return .1 + .9 * epoch_progress / WARMUP
    fraction = min((epoch_progress - WARMUP) / (epochs - WARMUP), 1.0)
    return .01 + .99 * (1 + math.cos(math.pi * fraction)) / 2


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def deadline_or_stop(args):
    return (args.deadline_unix is not None and time.time() >= args.deadline_unix
            or args.stop_file is not None and args.stop_file.exists())


def execute_epoch(model, loader, optimizer, scaler, device, args, epoch, effective_batch, total_epochs):
    model.train()
    accumulation = effective_batch // args.batch
    total_steps = math.ceil(len(loader.dataset) / effective_batch)
    profile_steps = args.profile_steps
    steps = profile_steps or total_steps
    if steps > total_steps:
        raise ValueError("Profile steps exceed the number of complete optimization groups")
    warm_steps = min(8, steps - 1) if profile_steps else 0
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    loss_sum = torch.zeros((), device=device)
    optimization_steps = 0

    def count_step(*unused):
        nonlocal optimization_steps
        optimization_steps += 1

    with optimizer.register_step_post_hook(count_step):
        samples = timed_samples = 0
        elapsed_start = time.perf_counter()
        for step, group in enumerate(itertools.islice(batches_for_update(loader, accumulation), steps)):
            if deadline_or_stop(args):
                raise InterruptedError("Stopped before the current epoch was complete")
            if step == warm_steps:
                sync(device)
                if args.profile_ready:
                    save_json(args.profile_ready, {"pid": os.getpid(), "warmup_steps": warm_steps})
                    wait_deadline = time.monotonic() + 180
                    while not args.profile_go.exists():
                        if time.monotonic() >= wait_deadline or deadline_or_stop(args):
                            raise TimeoutError("Profile timing barrier was not released")
                        time.sleep(.05)
                elapsed_start = time.perf_counter()
                timed_samples = samples
            step_size = sum(len(batch[0]) for batch in group)
            factor = schedule(epoch - 1 + step / total_steps, total_epochs)
            for entry in optimizer.param_groups:
                entry["lr"] = entry["initial_lr"] * factor
            optimizer.zero_grad(set_to_none=True)
            for batch in group:
                images, targets = batch[:2]
                images = images.to(device, non_blocking=True)
                if args.task == "seg":
                    targets = targets.to(device, dtype=torch.long, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=args.precision != "fp32"):
                    predictions = model(images, batch[2]) if args.task == "cls" else model(images)
                if args.task == "cls":
                    loss = model.head.loss(predictions, targets)
                else:
                    loss = segmentation_loss(predictions, targets)
                scaler.scale(loss * (len(images) / step_size)).backward()
                loss_sum += loss.detach() * len(images)
            scaler.step(optimizer)
            scaler.update()
            samples += step_size
    sync(device)
    elapsed = time.perf_counter() - elapsed_start
    loss = float(loss_sum / samples)
    if not math.isfinite(loss):
        raise FloatingPointError("Teacher objective is not finite")
    if optimization_steps == 0:
        raise FloatingPointError("Teacher made no finite optimizer update")
    if profile_steps and not bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()):
        raise FloatingPointError("Nonfinite teacher parameters after profiling")
    count = samples - timed_samples
    return dict(train_loss=loss, samples=samples, profiled_images=count, optimizer_steps=optimization_steps,
                attempts=steps, skipped_steps=steps - optimization_steps, warmup_steps=warm_steps,
                elapsed_seconds=elapsed, images_per_second=count / elapsed,
                seconds_per_step=elapsed / (steps - warm_steps))


@torch.inference_mode()
def validate(model, loader, device, task):
    from metrics import confusion_matrix, macro_f1
    from voc_heads.segmentation import SegmentationHead

    model.eval()
    predictions, truth = [], []
    if task == "seg":
        restorer = SegmentationHead()
        matrix = np.zeros((21, 21), dtype=np.int64)
    for _, images, geometry, labels in loader:
        images = images.to(device, non_blocking=True)
        if task == "cls":
            predictions.append(model(images, geometry).sigmoid().cpu().numpy())
            truth.append(torch.stack(labels).numpy())
        else:
            masks = restorer.predict(model(images), geometry)
            matrix += confusion_matrix([mask.cpu().numpy() for mask in masks], labels)
    if task == "cls":
        return macro_f1(np.concatenate(predictions), np.concatenate(truth), threshold=.5)
    hits = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - hits
    active = union > 0
    if not active.any():
        raise ValueError("Segmentation validation has no labelled pixel")
    return float((hits[active] / union[active]).mean())


def seeded(epoch=0):
    seed = SEED + epoch
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def train(args, split, device):
    config = dict(SETTINGS[args.task], task=args.task, seed=SEED, batch=args.batch,
                  precision=args.precision, training_count=len(split["teacher_train"]),
                  dev_count=len(split["teacher_dev"]), pretrained_sha256=digest(args.pretrained),
                  split_sha256=digest(args.split), torch=str(torch.__version__),
                  code_sha256=digest(__file__))
    effective = config["effective_batch"]
    if args.batch > effective or effective % args.batch:
        raise ValueError(f"{args.task} batch must divide its effective batch of {effective}")
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path, teacher_path = (output / name for name in ("last.pth", "best.pth", "teacher.pth"))
    manifest_path = output / "manifest.json"
    if args.profile_steps and last_path.exists():
        raise ValueError("Profiling must use a separate output directory")
    if not args.profile_steps and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["config"] != config or manifest["epochs"] != config["epochs"]
                or manifest["teacher_sha256"] != digest(teacher_path)):
            raise ValueError("Existing complete teacher has changed")
        print(f"Teacher {args.task} is already complete", flush=True)
        return
    seeded()
    last = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.is_file() else None
    if last and last["config"] != config:
        raise ValueError("Teacher training configuration changed after checkpoint")
    model = build_teacher(args.task, args.pretrained if last is None else None).to(device)
    optimizer = build_optimizer(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    history = []
    best_score = -math.inf
    best_epoch = 0
    if last:
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        scaler.load_state_dict(last["scaler"])
        history, best_score, best_epoch = last["history"], last["best_score"], last["best_epoch"]
        if best_epoch == len(history):
            candidate_path = best_path if best_path.exists() else teacher_path
            found = torch.load(candidate_path, map_location="cpu", weights_only=True) if candidate_path.exists() else {}
            if found.get("epoch") != best_epoch or found.get("metric") != best_score:
                save_checkpoint(best_path, dict(task=args.task, epoch=best_epoch, metric=best_score,
                                                config=config, model=last["model"]))
            del found
        del last

    ids = split["teacher_train"]
    if args.task == "cls":
        dataset = TeacherViews(args.data_root, ids, args.task, train=True)
        collate = collate_training_classification
    else:
        dataset, collate = SeededSegmentation(args.data_root, ids), None
    loader = build_loader(dataset, args, device, collate=collate, sampler=EpochSampler(dataset))
    if args.profile_steps:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        dataset.epoch.fill_(1)
        result = execute_epoch(model, loader, optimizer, scaler, device, args, 1, effective, config["epochs"])
        result.update(config)
        result["peak_reserved_bytes"] = (torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)
        result["peak_allocated_bytes"] = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        save_json(output / "profile.json", result)
        print(json.dumps({"profile": result}, allow_nan=False), flush=True)
        return
    dev_loader = build_loader(TeacherViews(args.data_root, split["teacher_dev"], args.task),
                              args, device, collate=collate_validation)
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        seeded(epoch)
        dataset.epoch.fill_(epoch)
        started = time.perf_counter()
        try:
            row = execute_epoch(model, loader, optimizer, scaler, device, args, epoch, effective, config["epochs"])
        except InterruptedError:
            print(f"Suspended after {len(history)} complete {args.task} epochs", flush=True)
            return
        metric = validate(model, dev_loader, device, args.task)
        if not math.isfinite(metric) or not 0 <= metric <= 1:
            raise ValueError("Teacher development score is not a finite rate")
        improved = metric > best_score
        if improved:
            best_epoch, best_score = epoch, metric
        row.update(epoch=epoch, dev_metric=metric, epoch_seconds=time.perf_counter() - started)
        history.append(row)
        checkpoint = dict(model=model.state_dict(), task=args.task, epoch=epoch, metric=metric, config=config)
        save_checkpoint(last_path, dict(**checkpoint, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                        history=history, best_epoch=best_epoch, best_score=best_score))
        if improved:
            save_checkpoint(best_path, checkpoint)
        save_json(output / "history.json", history)
        print(json.dumps(row, allow_nan=False), flush=True)

    if best_path.exists():
        best_path.replace(teacher_path)
    selected = torch.load(teacher_path, map_location="cpu", weights_only=True)
    if selected["task"] != args.task or selected["epoch"] != best_epoch or selected["metric"] != best_score:
        raise ValueError("Exported teacher does not match the selected development checkpoint")
    save_json(manifest_path, dict(
        config=config, task=args.task, epochs=config["epochs"], best_epoch=best_epoch, dev_metric=best_score,
        teacher_sha256=digest(teacher_path), teacher_size=teacher_path.stat().st_size,
        metric_name="macro_f1" if args.task == "cls" else "miou", history=history,
    ))


@torch.inference_mode()
def cache(args, split, device):
    ids = split["train"]
    args.out.mkdir(parents=True, exist_ok=True)
    teacher_record_path = args.teacher.parent / "manifest.json"
    teacher_manifest = json.loads(teacher_record_path.read_text(encoding="utf-8"))
    teacher_sha = digest(args.teacher)
    if teacher_manifest.get("teacher_sha256") != teacher_sha or teacher_manifest.get("task") != args.task:
        raise ValueError("Teacher feature extraction requires the selected, complete checkpoint")
    if teacher_manifest.get("epochs") != SETTINGS[args.task]["epochs"]:
        raise ValueError("Teacher training horizon is incomplete")
    spec = dict(task=args.task, canvas=CANVAS, ids=ids, train_images=len(ids), images=len(ids), views=2,
                teacher_sha256=teacher_sha, split_sha256=digest(args.split), dtype="float16",
                channels=1024 if args.task == "cls" else 128,
                point_rule=None if args.task == "cls" else "max256_stride4_centers_balanced_fg_bg")
    spec_path = args.out / "cache_spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        raise ValueError("Cached features were created using a different teacher, geometry or split")
    save_json(spec_path, spec)
    pending = [image_id for image_id in ids if not (args.out / f"{image_id}.npz").is_file()]
    if pending:
        model = build_teacher(args.task).to(device)
        model.load_state_dict(torch.load(args.teacher, map_location="cpu", weights_only=True)["model"])
        model.eval()
        capture = []

        def capture_inputs(_module, inputs):
            capture.append(inputs[0])

        layer = model.head.classifier if args.task == "cls" else model.decoder.classifier
        loader = build_loader(TeacherViews(args.data_root, pending, args.task, cache=True), args,
                              device, collate=collate_cache)
        with layer.register_forward_pre_hook(capture_inputs):
            for image_ids, views, geometry, masks in loader:
                if deadline_or_stop(args):
                    print("Feature cache suspended; complete image shards retained", flush=True)
                    return
                values = []
                for view, images in enumerate(views):
                    capture.clear()
                    images = images.to(device, non_blocking=True)
                    model(images, geometry) if args.task == "cls" else model(images)
                    if len(capture) != 1:
                        raise RuntimeError("Unexpected number of feature tap invocations")
                    feature = capture.pop()
                    if args.task == "cls":
                        values.append(list(feature.half().cpu().numpy()))
                    else:
                        shape = feature.shape[-2:]
                        indices = [sample_segmentation_points(mask[view], shape,
                                   f"voc-seg-cache-v1/{image_id}/{view}")
                                   for image_id, mask in zip(image_ids, masks, strict=True)]
                        counts = [len(row) for row in indices]
                        features = feature.flatten(2).transpose(1, 2)
                        image_index = torch.as_tensor(np.repeat(np.arange(len(indices)), counts), device=device)
                        location = torch.as_tensor(np.concatenate(indices).astype(np.int64), device=device)
                        stacked = features[image_index, location].half().cpu().numpy()
                        values.append(list(zip(indices, np.split(stacked, np.cumsum(counts)[:-1]), strict=True)))
                for image_id, original, flipped in zip(image_ids, *values, strict=True):
                    save_views(args.out / f"{image_id}.npz", args.task, original, flipped)
    save_json(args.out / "manifest.json", dict(
        **spec, files={image_id: digest(args.out / f"{image_id}.npz") for image_id in ids},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "cache"):
        command = actions.add_parser(action)
        command.add_argument("--task", choices=tuple(SETTINGS), required=True)
        for name in ("data-root", "split", "out"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--batch", type=int, default=4)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--device", default="cuda")
        command.add_argument("--deadline-unix", type=float)
        command.add_argument("--stop-file", type=Path)
        if action == "train":
            command.add_argument("--pretrained", type=Path, required=True)
            command.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp16")
            command.add_argument("--profile-steps", type=int, default=0)
            command.add_argument("--profile-ready", type=Path)
            command.add_argument("--profile-go", type=Path)
        else:
            command.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0:
        parser.error("Batch must be positive and workers nonnegative")
    if args.action == "train":
        if args.profile_steps < 0 or bool(args.profile_ready) != bool(args.profile_go):
            parser.error("Both profile barrier paths are required together")
        if args.profile_ready and not args.profile_steps:
            parser.error("The timing barrier requires profiling")
        if args.device == "cpu" and args.precision != "fp32":
            parser.error("CPU execution uses fp32")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("No GPU visible to PyTorch")
    torch.set_num_threads(1)
    split = checked_split(args.split, args.data_root)
    (train if args.action == "train" else cache)(args, split, device)


if __name__ == "__main__":
    main()
