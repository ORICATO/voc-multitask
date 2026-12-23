"""Baseline training: ConvNeXt V2-Base + classification/detection/segmentation heads."""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from backbone import build_backbone
from data import VOCMultiTask, collate, split_ids
from metrics import detection_map, macro_f1, mean_iou
from model import MultiTaskModel
from voc_heads import MultiTaskHeads


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4, help="per-GPU batch")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--canvas", type=int, default=512)
    parser.add_argument("--lr-backbone", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--clip", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-batch", type=int, default=8)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.6)
    parser.add_argument("--class-threshold", type=float, default=0.5)
    parser.add_argument("--resume", default="")
    parser.add_argument("--max-steps", type=int, default=0, help="debug only: stop after N steps per epoch")
    parser.add_argument("--train-limit", type=int, default=0, help="debug only")
    parser.add_argument("--val-limit", type=int, default=0, help="debug only")
    return parser.parse_args()


def setup_distributed():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, dist.get_world_size()
    torch.cuda.set_device(0)
    return False, 0, 0, 1


def seed_everything(seed, rank):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


def param_groups(model, lr_backbone, lr_head, weight_decay):
    groups = []
    for prefix, lr in (("backbone", lr_backbone), ("heads", lr_head)):
        module = getattr(model, prefix)
        decay, no_decay = [], []
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def cosine_lambda(epoch, epochs, warmup):
    if epoch < warmup:
        return (epoch + 1) / max(1, warmup)
    progress = (epoch - warmup) / max(1, epochs - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_loader(args, train, rank, world_size):
    train_ids, val_ids = split_ids(args.data, args.seed, args.train_ratio)
    ids = train_ids if train else val_ids
    if train and args.train_limit:
        ids = ids[:args.train_limit]
    if not train and args.val_limit:
        ids = ids[:args.val_limit]
    dataset = VOCMultiTask(args.data, ids, train=train, canvas=args.canvas,
                           with_original=not train)
    if train:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                     shuffle=True, drop_last=True)
        loader = DataLoader(dataset, batch_size=args.batch, sampler=sampler,
                            num_workers=args.workers, collate_fn=collate, pin_memory=True,
                            drop_last=True, persistent_workers=args.workers > 0)
    else:
        sampler = None
        loader = DataLoader(dataset, batch_size=args.val_batch, shuffle=False,
                            num_workers=args.workers, collate_fn=collate, pin_memory=True,
                            persistent_workers=args.workers > 0)
    return loader, sampler, len(dataset)


@torch.no_grad()
def evaluate(model, loader, device, args):
    heads = model.heads
    heads.eval()
    probabilities, class_labels = [], []
    predictions, ground_truths = [], []
    seg_predictions, seg_truths = [], []
    for images, targets, geometry, batch in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = heads(model.backbone(images), geometry)
        results = heads.predict(outputs, geometry, class_threshold=args.class_threshold,
                                score_threshold=args.score_threshold, nms_iou=args.nms_iou)
        for item, target, meta in zip(results, targets, batch):
            probabilities.append(item["class_probabilities"].float().cpu().numpy())
            class_labels.append(target["class_labels"].numpy())
            predictions.append({"boxes": item["boxes"].float().cpu().numpy(),
                                "labels": item["labels"].cpu().numpy(),
                                "scores": item["scores"].float().cpu().numpy()})
            ground_truths.append({"boxes": meta["original_boxes"].numpy(),
                                  "labels": meta["original_labels"].numpy()})
            seg_predictions.append(item["mask"].cpu().numpy())
            seg_truths.append(meta["original_mask"].numpy())
    f1 = macro_f1(np.stack(probabilities), np.stack(class_labels))
    mean_ap, per_class_ap = detection_map(predictions, ground_truths)
    miou, per_class_iou = mean_iou(seg_predictions, seg_truths)
    return {"f1": f1, "mAP50": mean_ap, "mIoU": miou, "mean": (f1 + mean_ap + miou) / 3.0,
            "per_class_ap": per_class_ap, "per_class_iou": per_class_iou,
            "images": len(seg_truths)}


def main():
    args = parse_args()
    distributed, rank, local_rank, world_size = setup_distributed()
    seed_everything(args.seed, rank)
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda", local_rank)

    backbone = build_backbone(args.weights, pretrained=True)
    heads = MultiTaskHeads()
    model = MultiTaskModel(backbone, heads).to(device)
    optimizer = torch.optim.AdamW(
        param_groups(model, args.lr_backbone, args.lr_head, args.weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: cosine_lambda(epoch, args.epochs, args.warmup))
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    train_loader, train_sampler, train_size = build_loader(args, True, rank, world_size)
    val_loader, _, val_size = build_loader(args, False, rank, world_size)
    if rank == 0:
        print(f"train={train_size} val={val_size} world={world_size} "
              f"batch/GPU={args.batch} effective={args.batch * world_size}", flush=True)

    start_epoch = 0
    best = -1.0
    if args.resume and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location="cpu")
        (model.module if distributed else model).load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best = checkpoint.get("best", -1.0)
        if rank == 0:
            print(f"resumed from {args.resume} at epoch {start_epoch}", flush=True)

    log_path = os.path.join(args.out, "metrics.csv")
    if rank == 0 and not os.path.exists(log_path):
        with open(log_path, "w", newline="") as handle:
            csv.writer(handle).writerow(
                ["epoch", "lr", "loss", "cls", "det", "seg", "f1", "mAP50", "mIoU",
                 "mean", "seconds", "peak_gb"])

    for epoch in range(start_epoch, args.epochs):
        if distributed:
            train_sampler.set_epoch(epoch)
        model.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)
        running = {"total": 0.0, "classification": 0.0, "detection": 0.0, "segmentation": 0.0}
        steps = 0
        started = time.time()
        for images, targets, geometry, _ in train_loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(images, geometry)
                losses = (model.module if distributed else model).compute_losses(
                    outputs, targets, geometry)
            loss = losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            for key in running:
                running[key] += float(losses[key].detach())
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        scheduler.step()
        seconds = time.time() - started
        peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
        torch.cuda.reset_peak_memory_stats(device)
        averaged = {k: v / max(1, steps) for k, v in running.items()}
        metrics = {}
        if rank == 0:
            metrics = evaluate(model.module if distributed else model, val_loader, device, args)
            lr = optimizer.param_groups[0]["lr"]
            print(json.dumps({"epoch": epoch + 1, **averaged, **{k: metrics[k] for k in
                              ("f1", "mAP50", "mIoU", "mean")},
                              "seconds": round(seconds, 1), "peak_gb": round(peak, 2),
                              "lr": lr}, ensure_ascii=False), flush=True)
            with open(log_path, "a", newline="") as handle:
                csv.writer(handle).writerow(
                    [epoch + 1, f"{lr:.6g}", f"{averaged['total']:.4f}",
                     f"{averaged['classification']:.4f}", f"{averaged['detection']:.4f}",
                     f"{averaged['segmentation']:.4f}", f"{metrics['f1']:.4f}",
                     f"{metrics['mAP50']:.4f}", f"{metrics['mIoU']:.4f}",
                     f"{metrics['mean']:.4f}", f"{seconds:.1f}", f"{peak:.2f}"])
            state = {"model": (model.module if distributed else model).state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "epoch": epoch, "best": best, "args": vars(args)}
            torch.save(state, os.path.join(args.out, "last.pth"))
            if metrics["mean"] > best:
                best = metrics["mean"]
                state["best"] = best
                torch.save(state, os.path.join(args.out, "best.pth"))
                with open(os.path.join(args.out, "best_metrics.json"), "w") as handle:
                    json.dump(metrics, handle, ensure_ascii=False, indent=2)
        if distributed:
            dist.barrier()

    if rank == 0:
        with open(os.path.join(args.out, "summary.json"), "w") as handle:
            json.dump({"best_mean": best, "epochs": args.epochs, "args": vars(args)}, handle,
                      ensure_ascii=False, indent=2)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
