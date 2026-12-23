"""One model forward per image and resolution. Cache the unmodified head outputs for development only."""
import argparse
import time

import numpy as np
import torch

from candidates import CandidateImage
from evaluation import CACHE, DATA, WEIGHT, OUT, validation_groups
from run_combo3 import SHA256, load_model
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.overall_rules import _restored
from voc_kd_inputs.voc_heads import ImageGeometry


def setup():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def geo_from(row):
    return ImageGeometry.letterbox(tuple(int(n) for n in row["shape"]), (int(row["size"]),)*2)


def extract(outputs, i, geo):
    levels = CandidateImage(outputs["detection"], i, geo).levels
    box, label, score, level_id = [], [], [], []
    for level, pool in enumerate(levels):
        points, classes = torch.where(pool.scores > .01)
        values = pool.scores[points, classes]
        if len(values) > 2500:
            values, top = values.topk(2500)
            points, classes = points[top], classes[top]
        valid = pool.valid_boxes[points]
        box.append(pool.boxes[points[valid]])
        label.append(classes[valid] + 1)
        score.append(values[valid])
        level_id.append(torch.full_like(classes[valid], level))
    logits = outputs["segmentation"][i].float()
    return {
        "p": outputs["classification"][i].sigmoid().cpu().numpy(),
        "logits": logits.cpu().numpy(),
        "boxes": torch.cat(box).cpu().numpy(),
        "labels": torch.cat(label).cpu().numpy(),
        "scores": torch.cat(score).cpu().numpy(),
        "level": torch.cat(level_id).cpu().numpy(),
        "shape": np.array(geo.original_size), "size": geo.canvas_size[0],
        "mask": _restored(logits, geo).argmax(0).to(torch.uint8).cpu().numpy(),
    }


def read_cache(image_id, size=512, split="val", with_logits=False):
    path = CACHE / f"{split}_{size}" / (image_id + ".npz")
    with np.load(path, allow_pickle=False) as data:
        row = {k: data[k] for k in data.files if with_logits or k != "logits"}
    row["image_id"] = image_id
    return row


@torch.inference_mode()
def cache(model, ids, size, split):
    folder = CACHE / f"{split}_{size}"
    folder.mkdir(parents=True, exist_ok=True)
    data = VOCMultiTask(str(DATA), ids, train=False, canvas=size, with_original=True)
    started = time.monotonic()
    for offset in range(0, len(ids), 4):
        names = ids[offset:offset+4]
        if all((folder / f"{sid}.npz").is_file() for sid in names):
            continue
        batch = [data[i] for i in range(offset, offset+len(names))]
        geometry = [r["geometry"] for r in batch]
        outputs = model(torch.stack([r["image"] for r in batch]).cuda(), geometry)
        for i,row in enumerate(batch):
            raw = extract(outputs, i, geometry[i])
            raw.update(gt_boxes=row["original_boxes"].numpy(), gt_labels=row["original_labels"].numpy(),
                       gt_cls=row["class_labels"].numpy(), gt_mask=row["original_mask"].numpy())
            temporary = folder / f"{row['image_id']}.pending.npz"
            np.savez(temporary, **raw)
            temporary.replace(folder / f"{row['image_id']}.npz")
        n = offset + len(names)
        if n == len(ids) or n % 256 == 0:
            print(f"{split} {size}  {n}/{len(ids)}  {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "train"], default="val")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512])
    args = parser.parse_args()
    setup()
    model, _ = load_model(WEIGHT, torch.device("cuda"))
    tr, va = split_ids(DATA)
    validation_groups(va)
    print(f"Verified epoch 27 {SHA256[:12]} / {torch.cuda.get_device_name()}", flush=True)
    for size in args.sizes:
        cache(model, tr if args.split == "train" else va, size, args.split)
