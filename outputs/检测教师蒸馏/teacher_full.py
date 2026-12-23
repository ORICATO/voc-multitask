"""Train the detection-only course FCOS on the fixed 1,258/315 split."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

import teacher


TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"


def ids_sha(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def course_ids(args):
    from data import split_ids

    raw = args.split.read_bytes()
    supplied = json.loads(raw)
    train, val = split_ids(args.data, 42, .8)
    if not (train == supplied["train"] and val == supplied["validation"]
            and len(train) == len(set(train)) == 1258 and len(val) == len(set(val)) == 315
            and set(train).isdisjoint(val) and ids_sha(train) == TRAIN_SHA and ids_sha(val) == VAL_SHA):
        raise ValueError("Course split differs from the archived ordered 1258/315 image IDs.")
    return train, val, raw


def selected_epoch(history):
    evaluated = (row for row in history if "dev" in row)
    return max(evaluated, key=lambda row: (row["dev"]["map50"], row["dev"]["tiny_hits"], -row["epoch"]),
               default={}).get("epoch")


def save_rng():
    state = teacher.rng_state()
    name, keys, pos, gaussian, cached = np.random.get_state()
    state["numpy"] = (name, keys.tolist(), pos, gaussian, cached)
    return state


def restore_rng(state):
    teacher.set_rng(state)
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype="uint32"), pos, gaussian, cached))


def protocol(args, raw):
    init_sha = teacher.sha(args.pretrained)
    if init_sha != teacher.PRETRAINED_SHA:
        raise ValueError(f"Unexpected ImageNet backbone SHA-256: {init_sha}")
    return dict(model="ConvNeXtV2-B + course FCOS", seed=args.seed, canvas=args.canvas, epochs=args.epochs,
                batch=args.batch, accum=args.accum, val_batch=args.val_batch, workers=args.workers,
                train_images=1258, dev_images=315, eval_every=2, lr_backbone=5e-5, lr_detection=3e-4,
                optimizer="AdamW", weight_decay=.05, warmup_epochs=1., schedule="one-epoch warmup then cosine",
                training_precision="fp16 AMP", eval_precision="fp32", selection_split="course_validation",
                selection=["map50", "tiny_hits", "earliest_epoch"], metric_units="map50 in percentage points",
                train_ids_sha256=TRAIN_SHA, validation_ids_sha256=VAL_SHA,
                pretrained_sha256=init_sha, split_sha256=hashlib.sha256(raw).hexdigest(),
                loop_sha256=teacher.sha(teacher.__file__))


def publish_snapshots(out, model, config, history, snapshots):
    row = history[-1]
    epoch = row["epoch"]
    names = [f"epoch{epoch}"] if epoch in (18, 20) else []
    if selected_epoch(history) == epoch:
        names.append("best")
    for name in names:
        path = out / (name + ".pth")
        teacher.atomic(path, dict(model=model.state_dict(), epoch=epoch, metrics=row["dev"], config=config), binary=True)
        snapshots[name] = dict(file=path.name, epoch=epoch, sha256=teacher.sha(path))


def run(args):
    start = time.monotonic()
    teacher.setup_imports(args.code)
    train, val, split_bytes = course_ids(args)
    config = protocol(args, split_bytes)
    teacher.check_time(args)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.cuda.get_device_name()
    if "T4" not in device:
        raise RuntimeError(f"This run requires a T4; detected {device}")
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    split_copy = out / "split.json"
    if split_copy.exists() and split_copy.read_bytes() != split_bytes:
        raise ValueError("The output directory contains a different archived split.")
    if not split_copy.exists():
        temporary = out / "split.json.partial"
        temporary.write_bytes(split_bytes)
        os.replace(temporary, split_copy)
    last = out / "last.pth"
    resume = last.is_file()
    if not resume and any((out / name).exists() for name in
                          ("report.json", "history.json", "best.pth", "epoch18.pth", "epoch20.pth")):
        raise ValueError("Prior training outputs exist without their resumable checkpoint.")
    model = teacher.Teacher(None if resume else args.pretrained).to(args.device)
    prefixes = dict(Counter(key.partition(".")[0] for key in model.state_dict()))
    if set(prefixes) != {"backbone", "detection"}:
        raise ValueError(f"Unexpected teacher state keys: {prefixes}")
    optimizer = teacher.optimizer_for(model, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    history, snapshots = [], {}
    started_unix = time.time() - (time.monotonic() - start)
    runtime = dict(torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), device=device)
    if resume:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["runtime"] != runtime:
            raise ValueError("Training protocol or CUDA runtime differs from the committed checkpoint.")
        history = saved["history"]
        if ([r["epoch"] for r in history] != list(range(1, saved["epoch"] + 1))
                or saved["best_epoch"] != selected_epoch(history)):
            raise ValueError("Invalid training history in the resumable checkpoint.")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"])
        started_unix = saved["started_unix"]
        snapshots = saved["previous_snapshots"]
        del saved
        # A crash can occur after last.pth was committed and before a selected file was published.
        publish_snapshots(out, model, config, history, snapshots)
        for info in snapshots.values():
            if teacher.sha(out / info["file"]) != info["sha256"]:
                raise ValueError(f"Selected checkpoint failed SHA-256: {info['file']}")
        teacher.atomic(out / "history.json", history)

    print("FULL_TRAIN", json.dumps(dict(device=device, resume_from=len(history), config=config)), flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        teacher.check_time(args)
        stats = teacher.train_epoch(model, args, train, optimizer, scaler, epoch)
        if stats["images"] != len(train) or stats["optimizer_steps"] + stats["amp_skipped_steps"] != math.ceil(len(train)/args.batch):
            raise ValueError("The completed training epoch has unexpected image or update counts.")
        row = dict(epoch=epoch, train=stats)
        if epoch % 2 == 0:
            metrics = teacher.evaluate(model, args, val)
            if metrics["images"] != len(val) or not math.isfinite(metrics["map50"]):
                raise ValueError("Incomplete course validation.")
            row["dev"] = metrics
        history.append(row)
        teacher.atomic(last, dict(epoch=epoch, model=model.state_dict(), config=config, runtime=runtime,
                                  optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=save_rng(),
                                  history=history, best_epoch=selected_epoch(history), previous_snapshots=snapshots,
                                  started_unix=started_unix), binary=True)
        publish_snapshots(out, model, config, history, snapshots)
        teacher.atomic(out / "history.json", history)
        print("EPOCH", json.dumps(row), flush=True)

    if set(snapshots) != {"epoch18", "epoch20", "best"} or len(history) != args.epochs:
        raise RuntimeError("The full training window or selected checkpoints are incomplete.")
    last_info = dict(file=last.name, epoch=history[-1]["epoch"], sha256=teacher.sha(last))
    finished_unix = time.time()
    result = dict(status="complete", config=config, device=device, runtime=runtime, completed_epochs=len(history),
                  model_state_prefix_counts=prefixes, pure_detection=True, train_validation_overlap=0,
                  best_epoch=selected_epoch(history), checkpoints=snapshots, resume_checkpoint=last_info,
                  history_sha256=teacher.sha(out / "history.json"), started_unix=started_unix, finished_unix=finished_unix,
                  elapsed_wall_seconds=finished_unix - started_unix, invocation_seconds=time.monotonic() - start,
                  train_seconds=sum(r["train"]["seconds"] for r in history),
                  validation_seconds=sum(r["dev"]["seconds"] for r in history if "dev" in r))
    teacher.atomic(out / "report.json", result)
    print("COMPLETE", json.dumps(result), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "data", "pretrained", "out", "split"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--deadline", type=float, default=0, help="Unix timestamp; resume from the last complete epoch")
    cli.set_defaults(seed=42, canvas=640, batch=4, accum=1, val_batch=4, epochs=20, workers=2, device="cuda")
    try:
        run(cli.parse_args())
    except teacher.TimeLimit:
        print("DEADLINE: resume from the last complete epoch.", flush=True)
        raise SystemExit(75)
    except torch.cuda.OutOfMemoryError as exc:
        print("CUDA_OOM", exc, flush=True)
        raise SystemExit(42)


if __name__ == "__main__":
    main()
