"""Reproducible 80-class-head-preserving YOLO26l VOC training and aligned cache."""

import argparse
import contextlib
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


VERSION = "8.4.30"
VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
VOC_TO_COCO = (4, 1, 14, 8, 39, 5, 2, 15, 56, 19, 60, 16, 17, 3, 0, 58, 18, 57, 6, 62)
ALIASES = {"aeroplane": "airplane", "motorbike": "motorcycle", "diningtable": "dining table",
           "pottedplant": "potted plant", "sofa": "couch", "tvmonitor": "tv"}
OFFICIAL_SHA = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
SPLIT_SHA = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
SIZE = 832
EFFECTIVE = 16
SEED = 42


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_write(path, data):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def atomic_save(path, payload):
    partial = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, partial)
    partial.replace(path)


def read_split(path):
    if sha(path) != SPLIT_SHA:
        raise ValueError("Unexpected course split SHA-256")
    split = json.loads(path.read_bytes())
    train, dev, all_train, validation = (split[k] for k in ("teacher_train", "teacher_dev", "train", "validation"))
    if ((len(train), len(dev), len(all_train), len(validation)) != (1058, 200, 1258, 315)
            or len(set(train + dev + validation)) != 1573 or set(train + dev) != set(all_train)):
        raise ValueError("Unexpected course VOC split membership")
    return split


def masked_bce(logits, targets):
    """Keep the original VOC-aligned logits and mask the other COCO columns."""
    if logits.shape != targets.shape or logits.shape[-1] != 80:
        raise ValueError("Expected 80-class logits and assignment targets")
    return F.binary_cross_entropy_with_logits(
        logits[..., VOC_TO_COCO].float(), targets[..., VOC_TO_COCO].float(), reduction="none")


def set_voc_class_loss(criterion):
    # Ultralytics 8.4.30 uses .sum() on the BCE result and computes the assigned
    # target denominator separately. Selected-column output preserves both reductions.
    for branch in (criterion.one2many, criterion.one2one):
        if branch.nc != 80:
            raise ValueError("Expected both end-to-end branches to preserve the COCO head")
        branch.bce = masked_bce
    return criterion


def restrict_predictions(output):
    if output.ndim != 3 or output.shape[1] != 84:
        raise ValueError("Expected the one-to-many YOLO26 tensor [B,4+80,N]")
    return output[:, [0, 1, 2, 3, *(4 + i for i in VOC_TO_COCO)], :]


def letterbox_geometry(original):
    h, w = original
    ratio = min(SIZE / h, SIZE / w)
    resized = (round(h * ratio), round(w * ratio))
    pad = (round((SIZE - resized[1]) / 2 - 0.1), round((SIZE - resized[0]) / 2 - 0.1))
    return resized, pad


def map_train_targets(boxes, labels, original, resized, pad, flipped):
    """VOC edge boxes in original coordinates to normalized YOLO target centers."""
    h, w = original
    rh, rw = resized
    left, top = pad
    xyxy = boxes.copy().reshape(-1, 4)
    if flipped:
        xyxy[:, [0, 2]] = w - xyxy[:, [2, 0]]
    xyxy[:, 0::2] = xyxy[:, 0::2] * (rw / w) + left
    xyxy[:, 1::2] = xyxy[:, 1::2] * (rh / h) + top
    xywh = np.concatenate(((xyxy[:, :2] + xyxy[:, 2:]) * 0.5, xyxy[:, 2:] - xyxy[:, :2]), axis=1)
    return xywh / SIZE, np.asarray(VOC_TO_COCO, dtype=np.int64)[labels - 1]


def restore_boxes(boxes, original, resized, pad):
    h, w = original
    rh, rw = resized
    left, top = pad
    out = boxes.clone()
    out[:, 0::2] = ((out[:, 0::2] - left) * (w / rw)).clamp(0, w)
    out[:, 1::2] = ((out[:, 1::2] - top) * (h / rh)).clamp(0, h)
    return out


def records(data_root, ids):
    where = data_root / "trainval"
    result = []
    for iid in ids:
        image = where / "trainval_images" / f"{iid}.jpg"
        ann = ET.parse(where / "trainval_annotations" / f"{iid}.xml").getroot()
        h, w = (int(ann.findtext("size/" + k)) for k in ("height", "width"))
        boxes, labels = [], []
        for obj in ann.findall("object"):
            xmin, ymin, xmax, ymax = (int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append([xmin - 1, ymin - 1, xmax, ymax])
            labels.append(VOC.index(obj.findtext("name")) + 1)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(labels, dtype=np.int64)
        if not image.is_file() or h < 1 or w < 1 or not (
                np.all(boxes[:, :2] >= 0) and np.all(boxes[:, 2:] <= [w, h])
                and np.all(boxes[:, 2:] > boxes[:, :2])):
            raise ValueError(f"Bad VOC image or detection annotation {iid}")
        result.append(dict(image_id=iid, image=image, boxes=boxes, labels=labels, size=(h, w)))
    return result


class VocImageViews(Dataset):
    def __init__(self, rows, flip_choices):
        self.rows, self.flip_choices = rows, flip_choices

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import cv2
        from ultralytics.utils.patches import imread

        cv2.setNumThreads(0)
        row = self.rows[index]
        frame = imread(str(row["image"]))
        if frame is None or tuple(frame.shape[:2]) != row["size"]:
            raise OSError(f"Cannot decode VOC JPEG with declared dimensions: {row['image']}")
        flipped = bool(self.flip_choices[index])
        if flipped:
            frame = cv2.flip(frame, 1)
        (rh, rw), (left, top) = resized, pad = letterbox_geometry(row["size"])
        frame = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        canvas[top:top + rh, left:left + rw] = frame[:, :, ::-1]
        image = torch.from_numpy(canvas).permute(2, 0, 1)
        return image, index, resized, pad, flipped


def stack_views(samples):
    return torch.stack([x[0] for x in samples]), [x[1:] for x in samples]


def image_loader(rows, batch, workers, device, epoch=None, flipped=False):
    if epoch is None:
        order, flags = None, np.full(len(rows), flipped, dtype=bool)
    else:
        random = np.random.default_rng(SEED + epoch)
        order = random.permutation(len(rows)).tolist()
        flags = random.integers(0, 2, size=len(rows)).astype(bool)
    return DataLoader(VocImageViews(rows, flags), batch_size=batch, num_workers=workers,
                      pin_memory=device.type == "cuda", sampler=order,
                      generator=torch.Generator().manual_seed(SEED + (epoch or 0)), collate_fn=stack_views)


def batch_targets(rows, geometry, device):
    batch_indices, boxes, labels = [], [], []
    for j, (i, resized, pad, flipped) in enumerate(geometry):
        row = rows[i]
        target_boxes, target_labels = map_train_targets(
            row["boxes"], row["labels"], row["size"], resized, pad, flipped)
        boxes.append(target_boxes)
        labels.append(target_labels)
        batch_indices.append(np.full(len(target_labels), j, dtype=np.int64))
    return {key: torch.as_tensor(np.concatenate(values)).to(device)
            for key, values in (("batch_idx", batch_indices), ("bboxes", boxes), ("cls", labels))}


def prepare_images(images, device):
    return images.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)


def yolo_check(model):
    names = model.names
    if (model.model[-1].nc != 80 or not getattr(model, "end2end", False) or len(names) != 80
            or any(names[i] != ALIASES.get(voc, voc) for i, voc in zip(VOC_TO_COCO, VOC, strict=True))):
        raise ValueError("YOLO checkpoint does not match the fixed dual-branch COCO class mapping")


def ultralytics_version():
    import ultralytics
    if ultralytics.__version__ != VERSION:
        raise ValueError(f"Expected ultralytics {VERSION}, got {ultralytics.__version__}")


def from_official(pretrained, device):
    from ultralytics import YOLO

    if sha(pretrained) != OFFICIAL_SHA:
        raise ValueError("Incorrect official YOLO26l checkpoint SHA-256")
    model = YOLO(str(pretrained), task="detect").model.float()
    yolo_check(model)
    # Inference checkpoints expose args as a mapping, training criterion expects
    # attributes. Preserve platform defaults and explicitly fix our run horizon.
    return model.to(device=device, memory_format=torch.channels_last)


def detection_windows(size, physical):
    if size < 1 or physical < 1 or EFFECTIVE % physical:
        raise ValueError("Physical batch must divide the fixed logical batch of 16")
    return [math.ceil(min(EFFECTIVE, size - start) / physical) for start in range(0, size, EFFECTIVE)]


def lr_factor(epoch_zero, fraction, epochs=40):
    progress = epoch_zero + fraction
    if progress < 3:
        return 0.1 + 0.9 * progress / 3
    position = min(1.0, (progress - 3) / max(epochs - 3, 1))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * position))


def cpu_voc_nms(restricted):
    """Same VOC best-class filtering and offset NMS without a compiled extension."""
    from ultralytics.utils.nms import TorchNMS
    from ultralytics.utils.ops import xywh2xyxy

    detections = []
    for row in restricted.cpu().transpose(1, 2):
        scores, labels = row[:, 4:].max(1)
        keep = (scores > .05).nonzero(as_tuple=True)[0]
        if len(keep) > 30_000:
            keep = keep[scores[keep].argsort(descending=True)[:30_000]]
        boxes, scores, labels = xywh2xyxy(row[keep, :4]), scores[keep], labels[keep]
        selected = TorchNMS.nms(boxes + labels[:, None] * 7680, scores, .60)[:100]
        detections.append(torch.cat((boxes, scores[:, None], labels[:, None].float()), dim=1)[selected])
    return detections


def torch_inference(model, loader, device, feature_capture=None):
    from ultralytics.utils.nms import non_max_suppression

    old_training, old_end2end = model.training, model.end2end
    model.eval()
    model.end2end = False
    nms_cpu = False
    try:
        with torch.inference_mode():
            for images, geometry in loader:
                output = model(prepare_images(images, device))[0]
                restricted = restrict_predictions(output)
                try:
                    detections = (cpu_voc_nms(restricted) if nms_cpu else non_max_suppression(
                        restricted.clone(), conf_thres=.05, iou_thres=.60, max_det=100, nc=20,
                        end2end=False, max_time_img=4.0))
                except (RuntimeError, NotImplementedError) as error:
                    if nms_cpu or (not isinstance(error, NotImplementedError) and
                                   not any(name in str(error).lower() for name in ("nms", "torchvision", "hip"))):
                        raise
                    nms_cpu = True
                    print("DET_POSTPROCESS_CPU", type(error).__name__, flush=True)
                    detections = cpu_voc_nms(restricted)
                features = feature_capture.pop("latest") if feature_capture is not None else None
                yield geometry, detections, features
    finally:
        model.end2end = old_end2end
        model.train(old_training)


def evaluate(model, rows, batch, workers, device):
    from metrics import detection_map

    predictions = []
    for geometry, detections, _ in torch_inference(model, image_loader(rows, batch, workers, device), device):
        cpu = [d.cpu() for d in detections]
        for (i, resized, pad, flipped), d in zip(geometry, cpu, strict=True):
            if flipped:
                raise ValueError("Detector dev must be unflipped")
            boxes = restore_boxes(d[:, :4], rows[i]["size"], resized, pad)
            predictions.append(dict(boxes=boxes.numpy(), labels=d[:, 5].long().numpy() + 1,
                                    scores=d[:, 4].numpy()))
    ap, per_class = detection_map(predictions, rows)
    return dict(map50=100 * float(ap), per_class_ap50=[100 * float(x) for x in per_class], images=len(rows))


def profile_barrier(directory, phase):
    if not directory:
        return
    path = Path(directory)
    (path / f"{phase}.{os.getpid()}.ready").touch()
    limit = time.monotonic() + 900
    while not (path / f"{phase}.go").exists():
        if time.monotonic() >= limit:
            raise TimeoutError(f"Profiling barrier {phase} timed out")
        time.sleep(0.10)


def run_epoch(model, criterion, ema, optimizer, scaler, rows, args, device, epoch):
    model.train()
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    iterator = iter(image_loader(rows, args.batch, args.workers, device, epoch))
    windows = detection_windows(len(rows), args.batch)
    if args.profile_steps:
        windows = windows[:args.profile_steps]
        if len(windows) != args.profile_steps or len(windows) <= args.profile_warmup:
            raise ValueError("Profile must fit within an epoch and include timed updates")
    timed_examples = examples = overflow = 0
    loss_total = torch.zeros((), device=device)
    started = time.monotonic()
    timed_start = started
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for j, count in enumerate(windows):
        if args.profile_steps and j == args.profile_warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            profile_barrier(args.profile_barrier, "timed")
            timed_start = time.monotonic()
        factor = lr_factor(epoch, (j + 1) / math.ceil(len(rows) / EFFECTIVE), args.epochs)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        optimizer.zero_grad(set_to_none=True)
        window_size = min(EFFECTIVE, len(rows) - j * EFFECTIVE)
        # Split one warmup update into stages without adding synchronization to the timed window.
        collect_stages = args.profile_steps and device.type == "cuda" and j == args.profile_warmup - 1
        stage_seconds = {}
        if collect_stages:
            torch.cuda.synchronize(device)
        stage_started = time.monotonic()

        def finish_stage(name):
            nonlocal stage_started
            if collect_stages:
                torch.cuda.synchronize(device)
                now = time.monotonic()
                stage_seconds[name] = stage_seconds.get(name, 0.0) + now - stage_started
                stage_started = now

        for _ in range(count):
            images, geometry = next(iterator)
            finish_stage("data_loader")
            with torch.autocast(device.type, enabled=args.precision != "fp32", dtype=dtype):
                images = prepare_images(images, device)
                finish_stage("input")
                preds = model(images)
                finish_stage("forward")
                summed_loss, _ = criterion(preds, batch_targets(rows, geometry, device))
                objective = summed_loss.float().sum() / window_size
                finish_stage("assignment_and_loss")
            scaler.scale(objective).backward()
            loss_total += objective.detach() * window_size
            finish_stage("backward")
            examples += len(geometry)
            if j >= args.profile_warmup:
                timed_examples += len(geometry)
        prior_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        overflow += int(scaler.get_scale() < prior_scale)
        if ema is not None and scaler.get_scale() >= prior_scale:
            ema.update(model)
        if collect_stages:
            finish_stage("optimizer_and_ema")
            print("DET_PHASE_SECONDS", json.dumps({key: round(value, 3) for key, value in stage_seconds.items()}),
                  flush=True)
        if args.profile_steps:
            print("DET_PROFILE_STEP", j + 1, len(windows), "elapsed", round(time.monotonic() - started, 2),
                  flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = time.monotonic()
    seconds = (end - timed_start) if args.profile_steps else (end - started)
    count = timed_examples if args.profile_steps else examples
    loss = float(loss_total) / examples
    if not math.isfinite(loss):
        raise ValueError("Non-finite detector loss")
    return dict(epoch=epoch + 1, seconds=seconds, images=count, loss=loss, skipped_updates=overflow,
                updates=len(windows) - (args.profile_warmup if args.profile_steps else 0),
                images_per_second=count / seconds,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)


def train(args):
    from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace
    from ultralytics.utils.torch_utils import ModelEMA

    split = read_split(args.split)
    device = torch.device(args.device)
    if args.precision != "fp32" and device.type != "cuda":
        raise ValueError("Use FP32 for CPU validation only")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train_rows = records(args.data_root, split["teacher_train"])
    dev_rows = [] if args.profile_steps else records(args.data_root, split["teacher_dev"])
    model = from_official(args.pretrained, device)
    model.args = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, "epochs": args.epochs, "imgsz": SIZE})
    model.requires_grad_(True)
    criterion = set_voc_class_loss(model.init_criterion())
    backbone_len = len(model.yaml["backbone"])
    groups = []
    for levels, lr in ((model.model[:backbone_len], 1e-5), (model.model[backbone_len:], 5e-5)):
        groups.append(dict(params=list(levels.parameters()), lr=lr, base_lr=lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    ema = ModelEMA(model)
    if args.profile_steps:
        profile_barrier(args.profile_barrier, "start")
        perf = run_epoch(model, criterion, ema, optimizer, scaler, train_rows, args, device, 0)
        json_write(args.out / "profile.json", perf)
        print("DET_PROFILE", json.dumps(perf), flush=True)
        return

    config = dict(pretrained_sha256=OFFICIAL_SHA, split_sha256=SPLIT_SHA, batch=args.batch, effective_batch=EFFECTIVE,
                  workers=args.workers, precision=args.precision, epochs=args.epochs, seed=SEED, ultralytics=VERSION,
                  torch_version=str(torch.__version__), code_sha256=sha(__file__))
    resume = args.out / "resume.pt"
    manifest = args.out / "manifest.json"
    teacher = args.out / "teacher.pt"
    if manifest.exists():
        proof = json.loads(manifest.read_bytes())
        if (proof["config"] == config and proof["complete"] and proof["teacher_sha256"] == sha(teacher)):
            return
        raise ValueError("Existing teacher manifest/checkpoint has different settings or hash")
    rows = []
    best_epoch, best_score = 0, -math.inf
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Detector checkpoint provenance differs")
        model.load_state_dict(saved["model"], strict=True)
        ema.ema.load_state_dict(saved["ema"], strict=True)
        ema.updates = saved["ema_updates"]
        scaler.load_state_dict(saved["scaler"])
        optimizer.load_state_dict(saved["optimizer"])
        rows, official = saved["history"], saved["official_dev"]
        best_epoch, best_score = saved["best_epoch"], saved["best_score"]
        torch.set_rng_state(saved["rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"], device)
        del saved
    else:
        official = evaluate(ema.ema, dev_rows, args.eval_batch, args.workers, device)
    criterion.updates = len(rows)
    criterion.o2m = criterion.decay(criterion.updates)
    criterion.o2o = criterion.total - criterion.o2m
    for epoch in range(len(rows), args.epochs):
        perf = run_epoch(model, criterion, ema, optimizer, scaler, train_rows, args, device, epoch)
        criterion.update()
        score = evaluate(ema.ema, dev_rows, args.eval_batch, args.workers, device)
        if not math.isfinite(score["map50"]):
            raise ValueError("Non-finite detector development AP50")
        rows.append(dict(**perf, dev=score))
        prev_best = best_epoch
        if score["map50"] > best_score:
            best_epoch, best_score = epoch + 1, score["map50"]
            atomic_save(args.out / f"selected_{best_epoch:02d}.pt",
                        dict(model=ema.ema.state_dict(), cfg=deepcopy(ema.ema.yaml),
                             names=dict(ema.ema.names), epoch=best_epoch, dev=score, config=config))
        atomic_save(resume, dict(config=config, model=model.state_dict(), ema=ema.ema.state_dict(),
                                 ema_updates=ema.updates, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                 history=rows, official_dev=official, best_epoch=best_epoch, best_score=best_score,
                                 rng_state=torch.get_rng_state(),
                                 gpu_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
        if prev_best and prev_best != best_epoch:
            (args.out / f"selected_{prev_best:02d}.pt").unlink(missing_ok=True)
        json_write(args.out / "progress.json", dict(complete=False, completed_epochs=epoch + 1, latest=rows[-1]))
        print("DET_EPOCH", epoch + 1, json.dumps(rows[-1]), flush=True)
    chosen = args.out / f"selected_{best_epoch:02d}.pt"
    payload = torch.load(chosen, map_location="cpu", weights_only=True)
    atomic_save(teacher, payload)
    proof = dict(complete=True, config=config, completed_epochs=len(rows), official_dev=official,
                 selected_epoch=best_epoch, selected_map50=best_score, teacher_sha256=sha(teacher), history=rows)
    json_write(manifest, proof)
    print("DET_COMPLETE", best_epoch, best_score, proof["teacher_sha256"], flush=True)


def cache_records(args):
    from ultralytics.engine.results import Boxes
    from ultralytics.nn.tasks import DetectionModel
    import feature_cache as legacy
    from compare_val315 import subset_flags
    from evidence import match_instances
    from voc_heads import assignment

    split = read_split(args.split)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    teacher_sha = sha(args.teacher)
    proof = json.loads((args.teacher.parent / "manifest.json").read_bytes())
    if not proof["complete"] or proof["teacher_sha256"] != teacher_sha:
        raise ValueError("Selected detector has no matching completed training receipt")
    payload = torch.load(args.teacher, map_location="cpu", weights_only=True)
    if payload["epoch"] != proof["selected_epoch"] or payload["config"]["split_sha256"] != SPLIT_SHA:
        raise ValueError("Selected detector metadata disagrees with training receipt")
    rows = records(args.data_root, split["train"][:args.limit])
    model = DetectionModel(deepcopy(payload["cfg"]), ch=3, nc=80, verbose=False)
    model.names = payload["names"]
    model.load_state_dict(payload["model"], strict=True)
    yolo_check(model)
    model.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)
    if tuple(int(x) for x in model.model[-1].stride) != assignment.STRIDES[:3]:
        raise ValueError("Unexpected trained YOLO neck strides")
    source = dict(teacher_sha256=teacher_sha, teacher_epoch=payload["epoch"], split_sha256=SPLIT_SHA,
                  teacher_size=SIZE, student_size=legacy.STUDENT_SIZE, class_mapping=list(VOC_TO_COCO),
                  torch=str(torch.__version__), ultralytics=VERSION, code_sha256=sha(__file__),
                  geometry_sha256=sha(Path(legacy.__file__)))
    source_path = args.out / "cache_source.json"
    if source_path.is_file() and json.loads(source_path.read_bytes()) != source:
        raise ValueError("Existing detection cache has different inputs")
    json_write(source_path, source)
    pending = [row for row in rows if not (args.out / f"{row['image_id']}.npz").is_file()]
    capture = {}
    def capture_neck(_module, inputs):
        capture["latest"] = tuple(inputs[0][:2])
    n = max(1, args.batch * 4)
    with model.model[-1].register_forward_pre_hook(capture_neck):
        for offset in range(0, len(pending), n):
            window = pending[offset:offset + n]
            collected = {}
            for flip, name in enumerate(legacy.VIEWS):
                loader = image_loader(window, args.batch, args.workers, device, flipped=bool(flip))
                for geometry, detections, feature_maps in torch_inference(model, loader, device, capture):
                    for feature, stride, channels in zip(feature_maps, legacy.STRIDES, legacy.CHANNELS, strict=True):
                        side = SIZE // stride
                        if feature.dtype != torch.float32 or tuple(feature.shape) != (len(geometry), channels, side, side):
                            raise ValueError(f"Unexpected trained YOLO neck map at stride {stride}: {tuple(feature.shape)}")
                    for j, ((i, resized, pad, flipped), dt) in enumerate(zip(geometry, detections, strict=True)):
                        row = window[i]
                        dt = dt.cpu().float()
                        dt[:, :4] = restore_boxes(dt[:, :4], row["size"], resized, pad)
                        result = SimpleNamespace(
                            orig_shape=row["size"], path=str(row["image"]), boxes=Boxes(dt, row["size"]),
                            feature_raster=(resized, pad), feature_maps=tuple(f[j] for f in feature_maps))
                        vectors, meta = legacy._matched_view(result, row["size"], row, flipped,
                                                             {i: i + 1 for i in range(20)}, match_instances, subset_flags)
                        collected.setdefault(row["image_id"], {})[name] = vectors, meta
            for iid, values in collected.items():
                legacy.save_shard(args.out, iid, [values[v][0] for v in legacy.VIEWS],
                                  {"image_id": iid, **{v: values[v][1] for v in legacy.VIEWS}})
            print("DET_CACHE", min(offset + n, len(pending)), len(pending), flush=True)
    totals = {name: dict(all=[0] * 3, ordinary=[0] * 3, tiny=[0] * 3, crowded=[0] * 3,
                         points=[0, 0], empty_images=0) for name in legacy.VIEWS}
    checksums = {}
    for row in rows:
        iid = row["image_id"]
        child = args.out / f"{iid}.npz"
        legacy._read_shard(child, iid, totals)
        checksums[iid] = sha(child)
    manifest = dict(complete=args.limit is None, images=len(rows), views=2 * len(rows), channels=list(legacy.CHANNELS),
                    ids=[row["image_id"] for row in rows], provenance=source, coverage=totals, shard_sha256=checksums)
    json_write(args.out / "cache_manifest.json", manifest)
    json_write(args.out / "manifest.json", manifest)
    print("DET_CACHE_COMPLETE", len(rows), 2 * len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action, weight in (("train", "pretrained"), ("cache", "teacher")):
        sub = subparsers.add_parser(action)
        for path in ("data-root", "split", "out", weight):
            sub.add_argument(f"--{path}", type=Path, required=True)
        sub.add_argument("--batch", type=int, default=4)
        sub.add_argument("--workers", type=int, default=4)
        sub.add_argument("--device", default="cuda:0")
    fit, cache = (subparsers.choices[name] for name in ("train", "cache"))
    fit.add_argument("--epochs", type=int, default=40)
    fit.add_argument("--eval-batch", type=int, default=4)
    fit.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp16")
    fit.add_argument("--profile-steps", type=int, default=0)
    fit.add_argument("--profile-warmup", type=int, default=8)
    fit.add_argument("--profile-barrier", type=Path)
    cache.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.batch < 1 or args.workers < 0 or (args.action == "train" and
            (args.epochs < 1 or EFFECTIVE % args.batch or args.eval_batch < 1 or
             args.profile_steps < 0 or args.profile_warmup < 0))
            or (args.action == "cache" and args.limit is not None and not 1 <= args.limit <= 1258)):
        parser.error("Invalid epoch, batch, worker or profile limits")
    ultralytics_version()
    args.out.mkdir(parents=True, exist_ok=True)
    (train if args.action == "train" else cache_records)(args)


if __name__ == "__main__":
    main()
