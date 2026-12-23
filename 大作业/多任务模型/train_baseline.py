"""Single-GPU joint fine-tuning of ConvNeXt V2-Base on the fixed course VOC split."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Subset

from voc_heads import MultiTaskHeads


BACKBONE = "convnextv2_base.fcmae_ft_in22k_in1k"
TRAIN_IDS = "2dbc8bb649e6f97c228eddb59b14055e8b559d60265d4f6469d1251119863241"
VAL_IDS = "90f457dc93bf0be4c3cb52fe8b9324ead0a4fafcadf564a29b35c7324e12eafb"
LOSS_NAMES = ("total", "classification", "detection", "segmentation", "focal", "giou", "centerness")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "train-ids", "val-ids", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--weights-file", type=Path, help="Local original timm .safetensors or .pth weights")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", nargs="?", const="auto", metavar="LAST_PT",
                        help="Restore the latest completed epoch (defaults to OUTPUT/last.pt)")
    parser.add_argument("--overfit16", action="store_true",
                        help="Use the first 16 training IDs without augmentation for training and diagnostics")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parser.parse_args()
    if min(args.batch_size, args.accum_steps, args.epochs) < 1 or args.workers < 0:
        parser.error("batch size, accumulation and epochs must be positive; workers must be nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    return args


def verify_split(path, count, expected_digest):
    ids = path.read_text(encoding="utf-8-sig").split()
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if len(set(ids)) != count or digest != expected_digest:
        raise ValueError(f"{path} differs from the agreed {count}-image course split")
    return digest


def write_atomic(path, writer):
    """Write next to the destination so replace is atomic even on mounted volumes."""
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    try:
        with tmp:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def save_json(path, obj):
    encoded = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    write_atomic(path, lambda handle: handle.write(encoded))


def save_torch(path, obj):
    write_atomic(path, lambda handle: torch.save(obj, handle))


@contextmanager
def exclusive_run(directory):
    """Advisory lock, released by the OS if the training process is interrupted."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def rng_state(device):
    name, keys, pos, gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), pos, gauss, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def rate_factor(update, total, warmup):
    if update < warmup:
        return 0.1 + 0.9 * update / max(1, warmup - 1)
    progress = (update - warmup) / max(1, total - warmup - 1)
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def train_epoch(backbone, heads, loader, optimizer, scaler, device, args, epoch):
    backbone.train()
    heads.train()
    optimizer.zero_grad(set_to_none=True)
    batches = len(loader)
    updates_per_epoch = math.ceil(batches / args.accum_steps)
    seen = 0
    skipped = 0
    sums = torch.zeros(len(LOSS_NAMES), dtype=torch.float64, device=device)
    for i, (images, targets, geometry) in enumerate(loader):
        if i % args.accum_steps == 0:
            # The last group and its last microbatch can both be short (1258 images).
            group_images = min(args.batch_size * args.accum_steps, len(loader.dataset) - seen)
            update = (epoch - 1) * updates_per_epoch + i // args.accum_steps
            factor = rate_factor(update, args.epochs * updates_per_epoch,
                                 min(3, args.epochs) * updates_per_epoch)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            outputs = heads(backbone(images), geometry)
            losses = heads.compute_losses(outputs, targets, geometry)
        values = torch.stack([losses[k].detach().float() for k in LOSS_NAMES])
        if not torch.isfinite(values).all().item():
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, batch {i + 1}")
        batch = images.shape[0]
        scaler.scale(losses["total"] * (batch / group_images)).backward()
        sums += values.double() * batch
        seen += batch
        del outputs, losses
        if (i + 1) % args.accum_steps == 0 or i + 1 == batches:
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < old_scale
            optimizer.zero_grad(set_to_none=True)
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == batches:
            print(f"epoch {epoch}/{args.epochs} | batch {i+1}/{batches} | loss {(sums[0]/seen).item():.4f}",
                  flush=True)
    if skipped:
        print(f"epoch {epoch}: AMP skipped {skipped}/{updates_per_epoch} optimizer updates", flush=True)
    if skipped == updates_per_epoch and scaler.get_scale() < 1:
        raise FloatingPointError("All optimizer updates overflowed even after reducing the AMP scale below 1")
    return dict(zip(LOSS_NAMES, (sums / seen).tolist())), skipped


def best_export(state):
    return {k: state[k] for k in ("format", "run_id", "config", "epoch", "best_score", "backbone", "heads")}


def check_resume_products(state, source, output):
    """Repair derivative files after interruption between the individual atomic writes."""
    if state["best_epoch"] == state["epoch"]:
        save_torch(output / "best.pt", best_export(state))
    else:
        source_best = output / "best.pt"
        if not source_best.is_file():
            source_best = source.parent / "best.pt"
        if not source_best.is_file():
            raise FileNotFoundError("Resuming an older best epoch requires its companion best.pt")
        best = torch.load(source_best, map_location="cpu", weights_only=True)
        if (best["run_id"], best["epoch"]) != (state["run_id"], state["best_epoch"]):
            raise ValueError("best.pt is from a different run or epoch")
        if source_best.resolve() != (output / "best.pt").resolve():
            save_torch(output / "best.pt", best)
    if source.resolve() != (output / "last.pt").resolve():
        save_torch(output / "last.pt", state)
    save_json(output / "history.json", state["history"])


def run(args):
    from baseline_data import VOCDataset, collate_batch
    from baseline_eval import validate

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check the T4 driver and PyTorch installation")
    train_digest = verify_split(args.train_ids, 1258, TRAIN_IDS)
    val_digest = verify_split(args.val_ids, 315, VAL_IDS)
    config = dict(model=BACKBONE, image_size=512, train_ids_sha256=train_digest, val_ids_sha256=val_digest,
                  batch_size=args.batch_size, accum_steps=args.accum_steps, epochs=args.epochs,
                  warmup_epochs=3, cosine_min_ratio=0.01, backbone_lr=5e-5, heads_lr=3e-4,
                  weight_decay=0.05, seed=args.seed, workers=args.workers, amp=device.type=="cuda",
                  overfit16=args.overfit16)
    output = args.output.resolve()
    history, best_score, best_epoch, start_epoch = [], -1.0, 0, 1
    run_id = uuid.uuid4().hex
    resume = None
    with exclusive_run(output):
        if args.resume is not None:
            source = output / "last.pt" if args.resume == "auto" else Path(args.resume).resolve()
            if (source != output / "last.pt" and (output / "last.pt").exists()):
                raise ValueError("Output already has last.pt; resume that checkpoint or use a fresh output directory")
            resume = torch.load(source, map_location="cpu", weights_only=True)
            if (resume.get("format") != 1 or "optimizer" not in resume or resume["config"] != config):
                raise ValueError("Resume requires a full last.pt with the same split, model and training settings")
            check_resume_products(resume, source, output)
            history = resume["history"]
            best_score, best_epoch = resume["best_score"], resume["best_epoch"]
            run_id, start_epoch = resume["run_id"], resume["epoch"] + 1
        elif any((output / name).exists() for name in ("last.pt", "best.pt", "history.json")):
            raise FileExistsError("Output contains a previous run; use --resume or a new output directory")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        provenance = resume["initialization"] if resume else {"id": BACKBONE, "source": "official timm weights"}
        overlay = None
        if args.weights_file and not resume:
            if not args.weights_file.is_file():
                raise FileNotFoundError(args.weights_file)
            overlay = {"file": str(args.weights_file.resolve())}
            with args.weights_file.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            provenance.update(local_filename=args.weights_file.name, sha256=digest.hexdigest())
        info = dict(config=config, run_id=run_id, initialization=provenance,
                    torch=str(torch.__version__), timm=timm.__version__,
                    device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu")
        save_json(output / "config.json", info)
        if start_epoch > args.epochs:
            print(f"Completed {args.epochs} epochs; best epoch {best_epoch}, score {best_score:.5f}")
            return
        backbone = timm.create_model(BACKBONE, pretrained=resume is None, pretrained_cfg_overlay=overlay,
                                     features_only=True, out_indices=(0, 1, 2, 3)).to(device)
        heads = MultiTaskHeads().to(device)
        optimizer = torch.optim.AdamW([
            {"params": backbone.parameters(), "lr": 5e-5, "base_lr": 5e-5},
            {"params": heads.parameters(), "lr": 3e-4, "base_lr": 3e-4}], weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=config["amp"], init_scale=128.0)
        if resume is not None:
            backbone.load_state_dict(resume["backbone"])
            heads.load_state_dict(resume["heads"])
            optimizer.load_state_dict(resume["optimizer"])
            scaler.load_state_dict(resume["scaler"])
            restore_rng(resume["rng"], device)
            del resume
        train = VOCDataset(args.data_root, args.train_ids, training=not args.overfit16)
        val = VOCDataset(args.data_root, args.val_ids, training=False)
        if args.overfit16:
            train = Subset(train, list(range(16)))
            val = train
            print("16-image diagnostic: evaluation uses the same fixed training images; use a separate output directory.")
        shuffle_gen = torch.Generator()
        val_gen = torch.Generator()
        loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                              pin_memory=device.type=="cuda", collate_fn=collate_batch)
        train_loader = DataLoader(train, shuffle=True, generator=shuffle_gen, **loader_options)
        val_loader = DataLoader(val, shuffle=False, generator=val_gen, **loader_options)
        for epoch in range(start_epoch, args.epochs + 1):
            begin = time.monotonic()
            shuffle_gen.manual_seed(args.seed + 2 * epoch)
            val_gen.manual_seed(args.seed + 2 * epoch + 1)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            loss_metrics, skipped = train_epoch(backbone, heads, train_loader, optimizer, scaler, device, args, epoch)
            train_seconds = time.monotonic() - begin
            backbone.eval()
            heads.eval()
            print(f"epoch {epoch}: validating {len(val)} images", flush=True)
            with torch.inference_mode():
                metrics = validate(backbone, heads, val_loader, device, amp_enabled=config["amp"])
            primary = [float(metrics[key]) for key in ("macro_f1", "map50", "miou")]
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in primary):
                raise ValueError(f"Invalid primary validation metrics: {primary}")
            score = sum(primary) / 3
            entry = dict(epoch=epoch, train_loss=loss_metrics, validation=metrics, score=score,
                         lr=[g["lr"] for g in optimizer.param_groups], skipped_updates=skipped,
                         train_seconds=train_seconds, validation_seconds=time.monotonic()-begin-train_seconds)
            if device.type=="cuda":
                entry.update(peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                             peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30)
            history.append(entry)
            if score > best_score:
                best_score, best_epoch = score, epoch
            state = dict(format=1, config=config, initialization=provenance, run_id=run_id, epoch=epoch,
                         best_score=best_score, best_epoch=best_epoch, history=history,
                         backbone=backbone.state_dict(), heads=heads.state_dict(),
                         optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=rng_state(device))
            save_torch(output / "last.pt", state)
            if best_epoch == epoch:
                save_torch(output / "best.pt", best_export(state))
            save_json(output / "history.json", history)
            print(f"epoch {epoch} saved | macro F1 {primary[0]:.4f} | mAP50 {primary[1]:.4f} | "
                  f"mIoU {primary[2]:.4f} | score {score:.4f} | best epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    run(parse_args())
