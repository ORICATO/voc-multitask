"""Fit the course FCOS head on the COCO RT-DETRv2-L ResNet-50-vd backbone."""

import argparse
import csv
import gc
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "IK29同划分_单任务教师微调"))

from teacher_data import (
    COURSE, COURSE_ROOT, TRAIN_SHA, VAL_SHA, WORKSPACE, audit_split, digest, encode_ids, image_path,
    read_json, save_json, trainval_root,
)
from train_teacher import atomic_checkpoint, configure_runtime, group_indices, learning_rates, state_sha

from data import read_boxes
from metrics import detection_map
from voc_heads.assignment import STRIDES, assign_points, make_points, valid_points
from voc_heads.detection import DetectionHead, _centerness
from voc_heads.geometry import ImageGeometry, VOC_CLASSES
from vendor.rtdetr.src.nn.backbone.presnet import PResNet

SEED, SIZE, EFFECTIVE, WARMUP, LIMIT, PATIENCE, MIN_EPOCH = 42, 640, 16, 3, 50, 8, 15
CHANNELS = (512, 1024, 2048)
FLOORS = np.asarray([1., 1e-7])
SCORE, NMS, EVAL_BATCH = .05, .6, 4
RELEASE = "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetrv2_r50vd_6x_coco_ema.pth"
SOURCE_REV = "0e359ab8821311d31108c3956111bf261a556056"
WEIGHT = WORKSPACE / "tmp/rtdetrv2_voc/rtdetrv2_r50vd_6x_coco_ema.pth"
METRICS_SHA = "bf89c71789c258ea1b55f9c3e3950d048ca36608137674ad875fb3c0880d2f79"


class DetectionTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = PResNet(depth=50, variant="d", return_idx=[0, 1, 2, 3], num_stages=4,
                                freeze_at=-1, freeze_norm=True, pretrained=False)
        if self.backbone.out_channels != [256, *CHANNELS] or self.backbone.out_strides != [4, 8, 16, 32]:
            raise ValueError("Unexpected ResNet-50-vd feature interface")
        self.head = DetectionHead()
        self.head.lateral = nn.ModuleList(nn.Conv2d(c, 128, 1) for c in CHANNELS)

    def forward(self, image):
        return self.head(self.backbone(image))

    def enable_updates(self, late):
        self.train()
        self.backbone.eval().requires_grad_(False)
        self.head.train().requires_grad_(True)
        if late:
            for stage in self.backbone.res_layers[2:]:
                stage.train().requires_grad_(True)


def load_official(model):
    if WEIGHT.stat().st_size != 172519423:
        raise ValueError("Unexpected byte count for official RT-DETRv2-L release")
    release_sha = digest(WEIGHT)
    checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True, mmap=True)
    stock = checkpoint["ema"]["module"]
    body = {key.removeprefix("backbone."): tensor for key, tensor in stock.items() if key.startswith("backbone.")}
    incompatible = model.backbone.load_state_dict(body, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f"Official RT-DETRv2-L backbone failed strict load: {incompatible}")
    return {"source": RELEASE, "source_revision": SOURCE_REV, "bytes": WEIGHT.stat().st_size,
            "sha256": release_sha, "weight_field": "ema.module.backbone", "loaded_tensors": len(body)}


def view_targets(size, xml_boxes, labels, flip):
    geometry = ImageGeometry(size, (SIZE, SIZE), (SIZE, SIZE), (0, 0), bool(flip))
    return geometry, {"boxes": geometry.voc_boxes_to_canvas(xml_boxes), "labels": labels}


def loss_weights(targets, geometries):
    """Get the course positive and centerness denominators before accumulation."""
    points, strides = make_points([(SIZE // stride,) * 2 for stride in STRIDES], "cpu")
    weights = []
    for target, geo in zip(targets, geometries, strict=True):
        matches, offsets = assign_points(points, strides, valid_points(points, geo), target["boxes"], target["labels"])
        positive = matches >= 0
        weights.append([positive.sum().item(), _centerness(offsets[positive]).sum().item()])
    return np.asarray(weights, dtype=np.float64)


class DetectionViews:
    def __init__(self, root, ids, training):
        self.ids = ids
        self.images = np.empty((len(ids), SIZE, SIZE, 3), dtype=np.uint8)
        self.geometry, self.targets, self.truth = [], [], []
        archive = root / "INIT-KD_ep29_native" / "ground_truth_npz"
        xml_root = trainval_root(root) / "trainval_annotations"
        for i, image_id in enumerate(ids):
            with Image.open(image_path(root, image_id)) as image:
                shape = image.height, image.width
                self.images[i] = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            boxes, labels = read_boxes(xml_root / f"{image_id}.xml")
            boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            original_geo, original_target = view_targets(shape, boxes, labels, False)
            if (not (original_target["boxes"][:, 2:] > original_target["boxes"][:, :2]).all()
                    or not ((labels >= 1) & (labels <= 20)).all()):
                raise ValueError(f"{image_id}: invalid VOC detection annotations")
            if training:
                flipped_geo, flipped_target = view_targets(shape, boxes, labels, True)
                self.geometry.append((original_geo, flipped_geo))
                self.targets.append((original_target, flipped_target))
            else:
                restored = original_geo.boxes_to_original(original_target["boxes"]).numpy()
                with np.load(archive / f"{image_id}.npz", allow_pickle=False) as gt:
                    if (not np.array_equal(gt["labels"], labels.numpy())
                            or restored.shape != gt["boxes"].shape
                            or not np.allclose(gt["boxes"], restored, atol=1e-4, rtol=0)):
                        raise ValueError(f"{image_id}: VOC XML differs from archived IK29 detection truth")
                    self.truth.append({"boxes": gt["boxes"], "labels": gt["labels"]})
                self.geometry.append((original_geo,))
        if training:
            self.weights = np.stack([
                loss_weights([item[v] for item in self.targets], [item[v] for item in self.geometry])
                for v in (0, 1)
            ], axis=1)

    def batch(self, indices, flips, training):
        x = torch.from_numpy(self.images[indices]).to("cuda").permute(0, 3, 1, 2).float().mul_(1 / 255)
        if flips.any():
            flip = torch.from_numpy(flips).to("cuda")
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        views = list(zip(indices, flips.astype(np.int8), strict=True))
        geometry = [self.geometry[i][v] for i, v in views]
        targets = [self.targets[i][v] for i, v in views] if training else None
        return x, targets, geometry


def make_optimizer(model):
    return torch.optim.AdamW([
        {"params": model.head.parameters(), "lr": 2e-4},
        {"params": model.backbone.res_layers[2:].parameters(), "lr": 2e-5},
    ], weight_decay=.01, fused=True)


def update(model, optimizer, data, indices, flips):
    totals = [data.weights[block, flips[block].astype(np.int8)].sum(axis=0) for block in indices]
    denominator = np.maximum(np.sum(totals, axis=0), FLOORS)
    run_loss = torch.zeros(3, device="cuda")
    optimizer.zero_grad(set_to_none=True)
    for block, count in zip(indices, totals, strict=True):
        images, targets, geometries = data.batch(block, flips[block], training=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
        terms = model.head.losses(logits, targets, geometries)
        pos_scale, center_scale = np.maximum(count, FLOORS) / denominator
        loss = torch.stack((terms["focal"] * pos_scale, terms["giou"] * center_scale,
                            terms["centerness"] * pos_scale))
        loss.sum().backward()
        run_loss.add_(loss.detach())
    optimizer.step()
    return run_loss


def candidate(model, data, physical):
    model.enable_updates(True)
    optim = make_optimizer(model)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(data.ids))[:6 * EFFECTIVE]
    flips = rng.random(len(data.ids)) < .5
    groups = list(group_indices(order, EFFECTIVE, physical))
    for block in groups[:2]:
        update(model, optim, data, block, flips)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for block in groups[2:]:
        loss = update(model, optim, data, block, flips)
    torch.cuda.synchronize()
    speed = 4 * EFFECTIVE / (time.perf_counter() - started)
    if not torch.isfinite(loss).all().item():
        raise ValueError("FCOS BF16 preflight produced a non-finite loss")
    free, _ = torch.cuda.mem_get_info()
    return {"physical_batch": physical, "images_per_second": speed, "eligible": free >= 512 * 1024**2,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "free_bytes_after": free}


def preflight(model, data, initial):
    rows = []
    for physical in (16, 8, 4, 2, 1):
        model.load_state_dict(initial, strict=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            row = candidate(model, data, physical)
        except torch.OutOfMemoryError:
            row = {"physical_batch": physical, "eligible": False, "error": "CUDA out of memory"}
        rows.append(row)
        print("profile", json.dumps(row), flush=True)
    feasible = [row for row in rows if row["eligible"]]
    if not feasible:
        raise RuntimeError("No physical batch fits with 512 MiB of reported GPU headroom")
    batch = max(feasible, key=lambda row: row["images_per_second"])["physical_batch"]
    stages = []
    for late in (False, True):
        model.load_state_dict(initial, strict=True)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        model.enable_updates(late)
        frozen = [(name, p) for name, p in model.backbone.named_parameters() if not p.requires_grad]
        active = [(name, p) for name, p in model.backbone.named_parameters() if p.requires_grad]
        before_frozen, before_active = state_sha(frozen), state_sha(active)
        before_head = state_sha(model.head.named_parameters())
        indices = np.arange(min(batch, 2))
        flips = np.zeros(len(data.ids), dtype=bool)
        loss = update(model, make_optimizer(model), data, [indices], flips)
        head_changed = before_head != state_sha(model.head.named_parameters())
        late_changed = before_active != state_sha(active)
        frozen_equal = before_frozen == state_sha(frozen) and all(p.grad is None for _, p in frozen)
        has_gradient = any(p.grad is not None and torch.count_nonzero(p.grad).item() for _, p in active)
        with torch.no_grad():
            images, _, _ = data.batch(indices, flips[indices], training=False)
            outputs = model(images)
        shapes = [list(level.class_logits.shape) for level in outputs]
        expected = [[len(indices), 20, SIZE // s, SIZE // s] for s in STRIDES]
        if (not frozen_equal or not head_changed or late_changed != late or has_gradient != late
                or shapes != expected or not torch.isfinite(loss).all().item()):
            raise ValueError(f"FCOS stage check failed for unfreeze={late}")
        stages.append({"late": late, "output_shapes": shapes, "frozen_unchanged": frozen_equal,
                       "head_changed": head_changed, "late_changed": late_changed, "backbone_gradient": has_gradient})
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial, strict=True)
    gc.collect()
    torch.cuda.empty_cache()
    return batch, {"profiles": rows, "checks": stages, "chosen": batch}


@torch.inference_mode()
def predict(model, data):
    model.eval()
    all_detections = []
    for begin in range(0, len(data.ids), EVAL_BATCH):
        indices = np.arange(begin, min(begin + EVAL_BATCH, len(data.ids)))
        images, _, geometry = data.batch(indices, np.zeros(len(indices), dtype=bool), training=False)
        result = model.head.predict(model(images), geometry, score_threshold=SCORE, nms_iou=NMS)
        all_detections.extend({name: tensor.cpu().numpy() for name, tensor in item.items()} for item in result)
    return all_detections


def score_detections(predictions, truth):
    score, aps = detection_map(predictions, truth, iou_threshold=.5, num_classes=20)
    return score, [float(ap) for ap in aps]


def train_epoch(model, optimizer, data, epoch, batch):
    rng = np.random.default_rng(np.random.SeedSequence((SEED, epoch)))
    order = rng.permutation(len(data.ids))
    flips = rng.random(len(data.ids)) < .5
    cumulative = torch.zeros(3, device="cuda")
    for block in group_indices(order, EFFECTIVE, batch):
        cumulative += update(model, optimizer, data, block, flips)
    steps = math.ceil(len(data.ids) / EFFECTIVE)
    values = (cumulative / steps).tolist()
    if not all(math.isfinite(x) for x in values):
        raise ValueError(f"Non-finite FCOS loss at epoch {epoch}")
    return dict(zip(("focal", "giou", "centerness"), values, strict=True)), steps, int(flips.sum())


def configuration(release):
    return {
        "teacher": "RT-DETRv2-L COCO EMA R50vd backbone + course FCOS", "official": release,
        "canvas": SIZE, "resize": "RGB direct square bilinear and [0,1] scaling", "head_channels": list(CHANNELS),
        "seed": SEED, "effective_batch": EFFECTIVE, "epochs_limit": LIMIT, "frozen_epochs": WARMUP,
        "patience": PATIENCE, "minimum_early_stop_epoch": MIN_EPOCH, "head_lr": 2e-4, "late_backbone_lr": 2e-5,
        "weight_decay": .01, "physical_candidates": [16, 8, 4, 2, 1], "train_dtype": "BF16 autocast",
        "validation_dtype": "FP32", "validation_batch": EVAL_BATCH, "score_threshold": SCORE, "nms_iou": NMS,
        "train_ids_sha256": TRAIN_SHA, "validation_ids_sha256": VAL_SHA,
        "gpu": torch.cuda.get_device_name(), "pytorch": str(torch.__version__),
    }


def train(root, out):
    configure_runtime()
    if digest(COURSE / "metrics.py") != METRICS_SHA:
        raise ValueError("The course metrics implementation changed")
    train_ids, val_ids, _ = audit_split(root, out if not (out / "数据核验.json").exists() else None)
    latest, best_path = out / "last.pth", out / "best.pth"
    previous = torch.load(latest, map_location="cpu", weights_only=True, mmap=True) if latest.exists() else None
    if previous and previous["finished"] and (out / "训练完成.json").exists():
        print("FCOS detection teacher already finished", flush=True)
        return
    model = DetectionTeacher()
    if previous:
        cfg = previous["configuration"]
        if WEIGHT.exists() and digest(WEIGHT) != cfg["official"]["sha256"]:
            raise ValueError("The original official checkpoint changed")
        model.load_state_dict(previous["model"], strict=True)
    else:
        cfg = configuration(load_official(model))
    print(f"official backbone {cfg['official']['loaded_tensors']} tensors SHA256 {cfg['official']['sha256']}", flush=True)
    print(f"caching {len(train_ids)} train views and {len(val_ids)} validation views", flush=True)
    data = DetectionViews(root, train_ids, training=True)
    val = DetectionViews(root, val_ids, training=False)
    if previous:
        model = model.to(device="cuda", memory_format=torch.channels_last)
        optimizer = make_optimizer(model)
        optimizer.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["rng"]["cpu"])
        torch.cuda.set_rng_state(previous["rng"]["cuda"])
        history, batch, finished = previous["history"], cfg["physical_batch"], previous["finished"]
        del previous
    else:
        initial = model.state_dict()
        model = model.to(device="cuda", memory_format=torch.channels_last)
        batch, checks = preflight(model, data, initial)
        del initial
        torch.manual_seed(SEED)
        cfg["physical_batch"] = batch
        save_json(out / "配置.json", cfg)
        save_json(out / "预检.json", checks)
        optimizer, history, finished = make_optimizer(model), [], False
    print(f"physical batch {batch}, effective batch {EFFECTIVE}", flush=True)
    best = max(history, key=lambda row: row["score"]) if history else None
    if best and (not best_path.exists() or
                 torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)["epoch"] != best["epoch"]):
        if history[-1]["epoch"] != best["epoch"]:
            raise ValueError("The best FCOS checkpoint is unavailable")
        atomic_checkpoint(best_path, {"model": model.state_dict(), "configuration": cfg,
                                      "epoch": best["epoch"], "score": best["score"]})
    remaining = () if finished else range(len(history) + 1, LIMIT + 1)
    for epoch in remaining:
        model.enable_updates(epoch > WARMUP)
        rates = learning_rates(optimizer, epoch, LIMIT)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        loss, count, flips = train_epoch(model, optimizer, data, epoch, batch)
        train_time = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
        optimizer.zero_grad(set_to_none=True)
        score, _ = score_detections(predict(model, val), val.truth)
        row = {"epoch": epoch, "train_images": len(train_ids), "updates": count, "flips": flips, "loss": loss,
               "lr": rates, "score": score, "train_seconds": train_time,
               "validation_seconds": time.perf_counter() - started - train_time, "peak_allocated_bytes": peak}
        improved = best is None or score > best["score"]
        if improved:
            best = row
        history.append(row)
        finished = epoch == LIMIT or (epoch >= MIN_EPOCH and epoch - best["epoch"] >= PATIENCE)
        atomic_checkpoint(latest, {"model": model.state_dict(), "configuration": cfg,
                                   "optimizer": optimizer.state_dict(), "history": history, "finished": finished,
                                   "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}})
        if improved:
            atomic_checkpoint(best_path, {"model": model.state_dict(), "configuration": cfg,
                                          "epoch": epoch, "score": score})
        save_json(out / "逐轮记录.json", history)
        print(f"epoch {epoch} mAP50 {100 * score:.4f}% best {best['epoch']} "
              f"train {train_time:.1f}s val {row['validation_seconds']:.1f}s", flush=True)
        if finished:
            break
    save_json(out / "训练完成.json", {"best_epoch": best["epoch"], "epoch_count": len(history),
                                    "best_map50": best["score"], "best_sha256": digest(best_path),
                                    "last_sha256": digest(latest), "train": len(train_ids), "validation": len(val_ids)})


def prediction_archive(path, predictions, ids):
    temporary = path.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w") as archive:
        archive.writestr(zipfile.ZipInfo("ids.txt"), encode_ids(ids), compress_type=zipfile.ZIP_DEFLATED)
        for key, detection in zip(ids, predictions, strict=True):
            buffer = io.BytesIO()
            np.savez(buffer, **detection)
            archive.writestr(zipfile.ZipInfo(f"{key}.npz"), buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    temporary.replace(path)


def rescore(path, ids, truth):
    predictions = []
    with zipfile.ZipFile(path) as archive:
        expected = {"ids.txt", *(f"{i}.npz" for i in ids)}
        if (set(archive.namelist()) != expected or len(archive.namelist()) != len(expected)
                or archive.read("ids.txt") != encode_ids(ids) or archive.testzip() is not None):
            raise ValueError("Prediction archive integrity or image order mismatch")
        for image_id in ids:
            with np.load(io.BytesIO(archive.read(f"{image_id}.npz")), allow_pickle=False) as row:
                record = {key: row[key] for key in ("boxes", "labels", "scores")}
            boxes, labels, scores = (record[k] for k in ("boxes", "labels", "scores"))
            if (boxes.shape != (len(labels), 4) or scores.shape != labels.shape or len(labels) > 100
                    or not np.isfinite(boxes).all() or not (boxes[:, 2:] > boxes[:, :2]).all()
                    or not ((scores > SCORE) & (scores <= 1)).all() or not ((labels >= 1) & (labels <= 20)).all()
                    or not np.issubdtype(labels.dtype, np.integer)):
                raise ValueError(f"Malformed FCOS predictions on {image_id}")
            predictions.append(record)
    return score_detections(predictions, truth)


def verify(root, out):
    configure_runtime()
    complete = read_json(out / "训练完成.json")
    if digest(out / "best.pth") != complete["best_sha256"] or digest(COURSE / "metrics.py") != METRICS_SHA:
        raise ValueError("The selected checkpoint or scorer changed")
    checkpoint = torch.load(out / "best.pth", map_location="cpu", weights_only=True, mmap=True)
    _, ids, _ = audit_split(root)
    model = DetectionTeacher()
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device="cuda", memory_format=torch.channels_last)
    data = DetectionViews(root, ids, training=False)
    path = out / "逐图预测.zip"
    prediction_archive(path, predict(model, data), ids)
    result, ap = rescore(path, ids, data.truth)
    if not math.isclose(result, checkpoint["score"], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"FCOS fresh reload differed: {result} vs {checkpoint['score']}")
    save_json(out / "独立复评.json", {
        "strict_reload": True, "images": len(ids), "epoch": checkpoint["epoch"], "map50": result,
        "per_class_ap50": dict(zip(VOC_CLASSES, ap, strict=True)), "prediction_sha256": digest(path),
        "best_sha256": complete["best_sha256"], "metrics_sha256": METRICS_SHA,
    })
    print(f"fresh reload verified epoch {checkpoint['epoch']} on {len(ids)} images at {100 * result:.6f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    parser.add_argument("--course-root", type=Path, default=COURSE_ROOT)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    (train if args.mode == "train" else verify)(args.course_root, args.output)


if __name__ == "__main__":
    main()
