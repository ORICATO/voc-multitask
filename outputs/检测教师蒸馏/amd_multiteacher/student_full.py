"""Train the matched AMD VOC students from the archived or fresh initialization."""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


EFFECTIVE_BATCH = 16
EPOCHS = 50
CHANNELS = {"cls": (1024, 1024), "seg": (128, 128), "p3": (128, 256), "p4": (128, 512)}
TASKS = ("cls", "seg", "det")
JOINT_RECIPE = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}
SCORE_ARGS = {"canvas": 512, "class_threshold": 0.5, "score_threshold": 0.05, "nms_iou": 0.60}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    write(partial)
    os.replace(partial, path)


def save_json(path, value):
    atomic(path, lambda partial: partial.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    ))


def save_state(path, value):
    atomic(path, lambda partial: torch.save(value, partial))


def batch_plan(ids, seed, epoch, batch_size, steps=None):
    """Same deterministic image order and horizontal views as the previous student."""
    indices = list(range(len(ids)))
    if not indices:
        raise ValueError("A student epoch requires at least one training image")
    random.Random(f"voc-student-shuffle/{seed}/{epoch}").shuffle(indices)
    if steps is not None:
        count = steps * EFFECTIVE_BATCH
        indices = (indices * math.ceil(count / len(indices)))[:count]
    views = [(i, bool(hashlib.sha256(
        f"voc-student-flip/{seed}/{epoch}/{ids[i]}".encode(),
    ).digest()[0] & 1)) for i in indices]
    return [views[i:i + batch_size] for i in range(0, len(views), batch_size)]


def learning_rate_factor(epoch):
    if not 1 <= epoch <= EPOCHS:
        raise ValueError("Epoch is outside the 50-epoch protocol")
    if epoch <= 3:
        return epoch / 3
    return .5 * (1 + math.cos(math.pi * (epoch - 4) / (EPOCHS - 3)))


def feature_distance(a, b):
    if a.shape != b.shape:
        raise ValueError("Student adapter and teacher feature channels differ")
    return (F.normalize(a.float(), dim=1, eps=1e-6) -
            F.normalize(b.float(), dim=1, eps=1e-6)).square().sum(dim=1)


def append_points(buffers, key, image, flat, vectors, weights):
    expected_channels = CHANNELS[key][1]
    if (flat.ndim != 1 or flat.dtype.kind not in "iu" or vectors.dtype != np.float16
            or vectors.shape != (len(flat), expected_channels)
            or len(weights) != len(flat)):
        raise ValueError(f"Invalid cached {key} feature shape or dtype")
    side = {"seg": 128, "p3": 64, "p4": 32}[key]
    if len(flat) and (flat.min() < 0 or flat.max() >= side ** 2 or not np.isfinite(vectors).all()):
        raise ValueError(f"Out-of-range point or nonfinite vector in {key}")
    buffers[key].append((np.full(len(flat), image, dtype=np.int64),
                         flat.astype(np.int64, copy=False), vectors, np.asarray(weights, dtype=np.float32)))


def pack_guide(rows):
    """Accumulate per-image KD and equal-object detector weights in CPU workers."""
    if not rows:
        raise ValueError("Cannot pack an empty feature batch")
    buffers = {key: [] for key in ("seg", "p3", "p4")}
    count = len(rows)
    cls = np.stack([row["cls"] for row in rows])
    if cls.shape != (count, 1024) or cls.dtype != np.float16 or not np.isfinite(cls).all():
        raise ValueError("Invalid cached classification vectors")
    packed = {"cls": torch.from_numpy(cls)}
    for image, row in enumerate(rows):
        points, vectors = row["seg"]
        append_points(buffers, "seg", image, points, vectors, np.full(len(points), 1 / (count * max(1, len(points)))))
        branches = [row["det"][i] for i in range(2)]
        all_objects = np.concatenate([branch[1] for branch in branches])
        objects, inverse, occurrences = np.unique(all_objects, return_inverse=True, return_counts=True)
        if any(len(flat) != len(gt) or gt.ndim != 1 or gt.dtype.kind not in "iu" for flat, gt, _ in branches):
            raise ValueError("Invalid cached detector object indices")
        if len(objects) and objects.min() < 0:
            raise ValueError("Negative cached detector object index")
        weights = 1 / (count * len(objects) * occurrences[inverse]) if len(objects) else []
        cursor = 0
        for key, (flat, _, vectors) in zip(("p3", "p4"), branches, strict=True):
            end = cursor + len(flat)
            append_points(buffers, key, image, flat, vectors, weights[cursor:end])
            cursor = end
    for key, levels in buffers.items():
        packed[key] = {field: torch.from_numpy(np.concatenate(values))
                       for field, values in zip(("images", "points", "teacher", "weights"),
                                                zip(*levels, strict=True), strict=True)}
    return packed


class FeatureAdapters(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleDict({key: nn.Linear(*counts, bias=False) for key, counts in CHANNELS.items()})

    def forward(self, features, guide):
        cls = feature_distance(self.layers["cls"](features["cls"]), guide["cls"]).mean()
        sparse = {}
        for key in ("seg", "p3", "p4"):
            points = guide[key]
            grid = features[key].flatten(2).transpose(1, 2)
            selected = grid[points["images"], points["points"]]
            distance = feature_distance(self.layers[key](selected), points["teacher"])
            sparse[key] = (points["weights"] * distance).sum()
        return {"cls": cls, "seg": sparse["seg"], "det": sparse["p3"] + sparse["p4"]}


class FeatureTaps:
    def __init__(self, model):
        self.tensors = {}
        self.handles = [model.heads.classification.classifier.register_forward_pre_hook(self.pooled)]
        layers = {"seg": model.heads.segmentation.fuse,
                  "p3": model.heads.detection.smooth[0], "p4": model.heads.detection.smooth[1]}
        for key, layer in layers.items():
            self.handles.append(layer.register_forward_hook(self.capture(key)))

    def pooled(self, _module, args):
        self.tensors["cls"] = args[0]

    def capture(self, key):
        def hook(_module, _args, value):
            self.tensors[key] = value
        return hook

    def take(self):
        result, self.tensors = self.tensors, {}
        if result.keys() != CHANNELS.keys():
            raise ValueError("Missing or unexpected student feature taps")
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.tensors.clear()


class TrainingViews(Dataset):
    def __init__(self, source, cache_dir):
        self.source = source
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.source)

    def __getitem__(self, request):
        from train_feature import training_view

        index, flip = request
        sample = training_view(self.source[index], flip)
        if self.cache_dir is None:
            return sample, None
        from feature_cache import load_points

        name, view = sample["image_id"], ("flip" if flip else "original")
        shard = f"{name}.npz"
        with np.load(self.cache_dir / "cls" / shard, allow_pickle=False) as cls:
            cls_vector = cls[view]
        with np.load(self.cache_dir / "seg" / shard, allow_pickle=False) as seg:
            seg_record = (seg[f"{view}_points"], seg[f"{view}_vectors"])
        det = load_points(self.cache_dir / "det", name, flip)
        return sample, {"cls": cls_vector, "seg": seg_record, "det": det}


def collate(items):
    samples, features = zip(*items, strict=True)
    return {
        "images": torch.stack([x["image"] for x in samples]),
        "geometry": [x["geometry"] for x in samples],
        "targets": [{k: x[k] for k in ("class_labels", "mask", "boxes", "labels")} for x in samples],
        "guide": pack_guide(features) if features[0] is not None else None,
    }


class BatchSampler:
    def __init__(self):
        self.plan = []

    def __iter__(self):
        return iter(self.plan)

    def __len__(self):
        return len(self.plan)


def on_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {key: on_device(value, device) for key, value in x.items()}
    if isinstance(x, list):
        return [on_device(value, device) for value in x]
    return x


def runtime_rng(device):
    return {"cpu": torch.get_rng_state(),
            "gpu": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(value, device):
    torch.set_rng_state(value["cpu"])
    if value["gpu"] is not None:
        torch.cuda.set_rng_state(value["gpu"], device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fixed_ids(split):
    doc = read(split)
    train, val = doc["train"], doc["validation"]
    if len(train) != 1258 or len(val) != 315 or len(set(train + val)) != 1573:
        raise ValueError("Expected 1,258 training and 315 disjoint validation IDs")
    return train


def cache_hashes(path, ids):
    result = {}
    for task in TASKS:
        folder = path / task
        candidates = [folder / x for x in ("manifest.json", "cache_manifest.json")]
        manifest = next((item for item in candidates if item.is_file()), None)
        if manifest is None or any(not (folder / f"{iid}.npz").is_file() for iid in ids):
            raise ValueError(f"Incomplete {task} cache")
        result[task] = sha(manifest)
    return result


def weights_from_config(path, hashes):
    config = read(path)
    weights = config["weights"]
    if (set(weights) != set(TASKS) or not all(0 < float(v) <= .1 for v in weights.values())
            or config["cache_manifests_sha256"] != hashes):
        raise ValueError("KD weights or cache hashes differ from the calibration")
    return {key: float(v) for key, v in weights.items()}


class Experiment:
    def __init__(self, args):
        from backbone import build_backbone
        from data import VOCMultiTask
        from model import MultiTaskModel
        from voc_heads import MultiTaskHeads

        self.args = args
        self.device = torch.device(args.device)
        self.source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if self.source.get("joint_recipe", JOINT_RECIPE) != JOINT_RECIPE:
            raise ValueError("Starting joint inference rules differ from the locked course rules")
        torch.manual_seed(args.seed)
        student = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
        student.load_state_dict(self.source["model"], strict=True)
        self.student = student.to(self.device).train().requires_grad_(True)
        self.kd = args.arm == "KD"
        self.adapters = FeatureAdapters().to(self.device) if self.kd else None
        self.taps = FeatureTaps(self.student) if self.kd else None
        torch.manual_seed(args.seed)
        self.groups = [{"params": list(self.student.backbone.parameters()), "lr": 5e-5},
                       {"params": list(self.student.heads.parameters()), "lr": 3e-4}]
        if self.adapters is not None:
            self.groups.append({"params": list(self.adapters.parameters()), "lr": 3e-4})
        self.optimizer = torch.optim.AdamW(self.groups, weight_decay=.05)
        self.params = list(itertools.chain.from_iterable(group["params"] for group in self.groups))
        self.scaler = torch.amp.GradScaler(args.device.split(":")[0], init_scale=128, enabled=args.precision == "fp16")
        self.dtype = DTYPES[args.precision]
        self.ids = fixed_ids(args.split)
        self.hashes = cache_hashes(args.cache_dir, self.ids) if self.kd else {}
        self.sampler = BatchSampler()
        source = VOCMultiTask(args.data_root, self.ids, False, canvas=512, with_original=False)
        dataset = TrainingViews(source, args.cache_dir if self.kd else None)
        self.loader = DataLoader(
            dataset, batch_sampler=self.sampler, collate_fn=collate, num_workers=args.workers,
            persistent_workers=args.workers > 0, pin_memory=self.device.type == "cuda",
            generator=torch.Generator().manual_seed(args.seed),
        )
        self.protocol = {"start": args.start, "arm": args.arm, "seed": args.seed, "epochs": EPOCHS,
                         "effective_batch": EFFECTIVE_BATCH, "batch": args.batch, "precision": args.precision,
                         "split_sha256": sha(args.split), "checkpoint_sha256": sha(args.checkpoint),
                         "cache_manifests_sha256": self.hashes, "source_sha256": sha(__file__)}

    def objectives(self, batch):
        images = batch["images"].to(self.device, non_blocking=True)
        targets = on_device(batch["targets"], self.device)
        geometry = batch["geometry"]
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            output = self.student(images, geometry)
            features = (self.adapters(self.taps.take(), on_device(batch["guide"], self.device))
                        if self.kd else {})
        truth = self.student.compute_losses(output, targets, geometry)
        return truth["total"], features

    def windows(self, epoch, steps=None):
        self.sampler.plan = batch_plan(self.ids, self.args.seed, epoch, self.args.batch, steps)
        sampler = iter(self.loader)
        for _ in range(math.ceil(len(self.sampler) / (EFFECTIVE_BATCH // self.args.batch))):
            yield list(itertools.islice(sampler, EFFECTIVE_BATCH // self.args.batch))

    def update(self, window, weights, ramp):
        count = sum(len(batch["geometry"]) for batch in window)
        retry_rng = runtime_rng(self.device) if self.scaler.is_enabled() else None
        for attempt in range(4):
            self.optimizer.zero_grad(set_to_none=True)
            results = {}
            for batch in window:
                ratio = len(batch["geometry"]) / count
                truth, kd = self.objectives(batch)
                total = truth + ramp * sum(weights[key] * term for key, term in kd.items())
                metrics = {"truth": truth, "objective": total, **kd}
                for key, value in metrics.items():
                    results[key] = results.get(key, 0) + ratio * value.detach()
                self.scaler.scale(total * ratio).backward()
            if not torch.isfinite(results["objective"]).item():
                raise FloatingPointError("Nonfinite student objective")
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.params, 10, error_if_nonfinite=not self.scaler.is_enabled())
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= old_scale:
                return results, count, attempt
            restore_rng(retry_rng, self.device)
        raise FloatingPointError("FP16 overflow persisted after retrying the same effective batch")

    def calibrate(self):
        if self.args.start != "E21" or not self.kd:
            raise ValueError("The common KD weights are calibrated only from E21/KD")
        probes = [p for stage in (2, 3) for p in self.student.backbone.stages[stage].blocks[-1].parameters()]
        by_term = {key: [] for key in ("truth", *TASKS)}
        for window in self.windows(1, 8):
            running = {key: [None] * len(probes) for key in by_term}
            count = sum(len(batch["geometry"]) for batch in window)
            for batch in window:
                ratio = len(batch["geometry"]) / count
                truth, kd = self.objectives(batch)
                terms = {"truth": truth, **kd}
                scale = 128. if self.dtype == torch.float16 else 1.
                for index, (key, term) in enumerate(terms.items()):
                    source_grads = torch.autograd.grad(term * (scale * ratio), probes,
                                                       retain_graph=index + 1 < len(terms), allow_unused=True)
                    for j, grad in enumerate(source_grads):
                        if grad is not None:
                            value = grad.detach().float() / scale
                            running[key][j] = value if running[key][j] is None else running[key][j] + value
            for key, grads in running.items():
                norms = [grad.norm() for grad in grads if grad is not None]
                by_term[key].append(float(torch.stack(norms).norm()) if norms else 0.)
        medians = {key: statistics.median(values) for key, values in by_term.items()}
        if not all(math.isfinite(value) and value > 0 for value in medians.values()):
            raise FloatingPointError(f"Calibration requires independently finite teacher gradients: {medians}")
        values = {key: min(.1, .1 * medians["truth"] / medians[key]) for key in TASKS}
        receipt = {"weights": values, "gradient_norms": by_term, "medians": medians, "batches": 8,
                   "cache_manifests_sha256": self.hashes, "protocol": self.protocol}
        save_json(self.args.kd_config, receipt)
        save_json(self.args.out / "calibration.json", receipt)
        print(json.dumps({"kd_calibrated": values}), flush=True)

    def profile(self, weights):
        args = self.args
        windows = self.windows(1, args.warmup_steps + args.profile_steps)
        for window in itertools.islice(windows, args.warmup_steps):
            self.update(window, weights, 1 / 3)
        synchronize(self.device)
        if args.profile_ready is not None:
            save_json(args.profile_ready, {"ready": True, "pid": os.getpid()})
            deadline = time.monotonic() + 300
            while not args.profile_go.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Student profile barrier timed out")
                time.sleep(.1)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        begin = time.perf_counter()
        images, retries = 0, 0
        for window in windows:
            _, count, failed = self.update(window, weights, 1 / 3)
            images += count
            retries += failed
        synchronize(self.device)
        elapsed = time.perf_counter() - begin
        if images != args.profile_steps * EFFECTIVE_BATCH:
            raise RuntimeError("Student profile did not process its intended workload")
        profile = {"elapsed_seconds": elapsed, "seconds_per_step": elapsed / args.profile_steps,
                   "images_per_second": images / elapsed, "images": images,
                   "optimizer_steps": args.profile_steps, "timed_steps": args.profile_steps,
                   "effective_batch": EFFECTIVE_BATCH, "amp_retries": retries,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0,
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0}
        save_json(args.out / "profile.json", {**self.protocol, **profile})
        print(json.dumps(profile), flush=True)

    def train(self, weights):
        args = self.args
        resume, history = args.out / "resume.pth", []
        if self.kd:
            self.protocol["kd_config_sha256"] = sha(args.kd_config)
        if resume.exists():
            saved = torch.load(resume, map_location="cpu", weights_only=True)
            if saved["protocol"] != self.protocol or len(saved["history"]) != saved["epoch"]:
                raise ValueError("Student resume state differs from the locked protocol")
            self.student.load_state_dict(saved["model"], strict=True)
            if self.adapters is not None:
                self.adapters.load_state_dict(saved["adapters"], strict=True)
            self.optimizer.load_state_dict(saved["optimizer"])
            self.scaler.load_state_dict(saved["scaler"])
            restore_rng(saved["rng"], self.device)
            history = saved["history"]
            del saved
        for epoch in range(len(history) + 1, EPOCHS + 1):
            started = time.perf_counter()
            factor = learning_rate_factor(epoch)
            for parameter, group in zip((5e-5, 3e-4, 3e-4), self.optimizer.param_groups):
                group["lr"] = parameter * factor
            totals, seen, retries, steps = {}, 0, 0, 0
            ramp = min(epoch / 3, 1.0)
            for window in self.windows(epoch):
                values, count, failed = self.update(window, weights, ramp)
                for key, value in values.items():
                    totals[key] = totals.get(key, 0) + value * count
                seen += count
                retries += failed
                steps += 1
                if steps % 20 == 0:
                    print(f"{args.start}-{args.arm} epoch {epoch}/{EPOCHS} step {steps}/79", flush=True)
            synchronize(self.device)
            if seen != 1258 or steps != 79:
                raise RuntimeError("Student epoch did not cover the assigned images and 79 updates")
            record = {"epoch": epoch, "images": seen, "optimizer_steps": steps, "amp_retries": retries,
                      "elapsed_seconds": time.perf_counter() - started,
                      "losses": {key: float(value) / seen for key, value in totals.items()},
                      "order_sha256": hashlib.sha256(json.dumps(self.sampler.plan).encode()).hexdigest()}
            history.append(record)
            save_state(resume, {"epoch": epoch, "protocol": self.protocol, "history": history,
                                "model": self.student.state_dict(),
                                "adapters": self.adapters.state_dict() if self.kd else None,
                                "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                                "rng": runtime_rng(self.device)})
            atomic(args.out / "history.jsonl", lambda partial: partial.write_text(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8"))
            print(json.dumps(record), flush=True)
        checkpoint = args.out / "student.pth"
        save_state(checkpoint, {"model": self.student.state_dict(),
                                "args": {**self.source.get("args", {}), **SCORE_ARGS},
                                "joint_recipe": JOINT_RECIPE, "epoch": EPOCHS,
                                "protocol": self.protocol})
        save_json(args.out / "manifest.json", {"status": "complete", **self.protocol,
                  "optimizer_steps": 79 * EPOCHS, "student_sha256": sha(checkpoint), "history": history})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "calibrate"))
    parser.add_argument("--start", choices=("E21", "Best", "Init"), required=True)
    parser.add_argument("--arm", choices=("GT", "KD"), required=True)
    for name in ("checkpoint", "data-root", "split", "cache-dir", "out", "kd-config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--precision", choices=tuple(DTYPES), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile-steps", type=int)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--profile-ready", type=Path)
    parser.add_argument("--profile-go", type=Path)
    args = parser.parse_args(argv)
    if (args.workers < 0 or args.warmup_steps < 0 or (args.profile_steps is not None and args.profile_steps <= 0)
            or (args.profile_ready is None) != (args.profile_go is None)):
        parser.error("Invalid loader or profile options")
    args.out.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(args)
    try:
        if args.command == "calibrate":
            experiment.calibrate()
        else:
            weights = weights_from_config(args.kd_config, experiment.hashes) if experiment.kd else {}
            if args.profile_steps is not None:
                experiment.profile(weights)
            else:
                experiment.train(weights)
    finally:
        if experiment.taps:
            experiment.taps.close()


if __name__ == "__main__":
    main()
