"""Verify the explicit 1057/201 teacher split and cache the official input views in host RAM."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
COURSE = HERE / "course"
sys.path.insert(0, str(COURSE))

from voc_heads.geometry import ImageGeometry, VOC_CLASSES

COURSE_ROOT = Path('大作业')
TRAIN_SHA = "d94ee331ddfcac22de0f999629c5af68a2fc538eb0e5ef54c0d64e0459645aa8"
VAL_SHA = "63de0723899c0a2893d7800db20504a850ff9940853835dec9385f3686918108"
FULL_TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
COURSE_VAL_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
VIEWS = {"classification": (384, Image.Resampling.BICUBIC), "segmentation": (512, Image.Resampling.BILINEAR)}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    temporary.replace(path)


def read_ids(path):
    return path.read_text(encoding="utf-8-sig").split()


def encode_ids(ids):
    return ("\n".join(ids) + "\n").encode()


def checked_ids(path, size, expected=None):
    ids = read_ids(path)
    if len(ids) != size or len(set(ids)) != size:
        raise ValueError(f"{path}: expected {size} distinct IDs")
    checksum = hashlib.sha256(encode_ids(ids)).hexdigest()
    if expected and checksum != expected:
        raise ValueError(f"{path}: ordered IDs differ from the frozen split")
    return ids


def trainval_root(root):
    return root / "VOCdataset" / "trainval"


def image_path(root, image_id):
    return trainval_root(root) / "trainval_images" / f"{image_id}.jpg"


def mask_path(root, image_id):
    return trainval_root(root) / "trainval_segmentations" / f"{image_id}.png"


def load_labels(root, ids):
    all_ids = set(ids)
    table = {image_id: [] for image_id in ids}
    for name in VOC_CLASSES:
        path = trainval_root(root) / "trainval_classification" / f"{name}_trainval.txt"
        rows = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        rows = [row for row in rows if row[0] in all_ids]
        labels = {image_id: int(label) for image_id, label in rows}
        if len(rows) != len(all_ids) or set(labels) != all_ids or not set(labels.values()) <= {-1, 0, 1}:
            raise ValueError(f"{path}: incomplete or invalid course classification labels")
        for image_id in ids:
            table[image_id].append(labels[image_id])
    return table


def load_truth(root, ids):
    _, _, table = audit_split(root)
    masks = []
    for image_id in ids:
        with Image.open(mask_path(root, image_id)) as image:
            masks.append(np.array(image, dtype=np.uint8))
    return np.asarray([table[i] for i in ids], dtype=np.int8), masks


def audit_split(root, destination=None):
    train = checked_ids(HERE / "inputs/teacher_train_ids.txt", 1057, TRAIN_SHA)
    dev = checked_ids(HERE / "inputs/teacher_dev_ids.txt", 201, VAL_SHA)
    full = checked_ids(HERE / "inputs/ik29_train_ids.txt", 1258, FULL_TRAIN_SHA)
    course_val = checked_ids(HERE / "inputs/course_validation_ids.txt", 315, COURSE_VAL_SHA)
    blind = checked_ids(HERE / "inputs/course_blind_ids.txt", 700)
    selected = set(train + dev)
    if set(train) & set(dev) or selected != set(full) or selected & set(course_val + blind):
        raise ValueError("Invalid overlap or missing teacher IDs")
    labels = load_labels(root, train + dev)
    if destination is not None:
        for image_id in train + dev:
            with Image.open(image_path(root, image_id)) as image, Image.open(mask_path(root, image_id)) as mask:
                pixels = np.asarray(mask)
                if image.size != mask.size or pixels.ndim != 2 or not ((pixels <= 20) | (pixels == 255)).all():
                    raise ValueError(f"{image_id}: invalid course image/mask pair")
                image.verify()
        destination.mkdir(parents=True, exist_ok=True)
        for name, ids in (("train_ids.txt", train), ("development_ids.txt", dev)):
            (destination / name).write_bytes(encode_ids(ids))
        save_json(destination / "数据核验.json", {
            "train_count": len(train), "development_count": len(dev), "train_sha256": TRAIN_SHA,
            "development_sha256": VAL_SHA, "ik29_train_sha256": FULL_TRAIN_SHA, "overlap": 0,
        })
    return train, dev, labels


class CachedViews:
    def __init__(self, root, ids, labels, task, training):
        size, interpolation = VIEWS[task]
        self.size = size
        self.ids = ids
        self.pixels = np.empty((len(ids), size, size, 3), dtype=np.uint8)
        self.geometry = []
        self.original_sizes = []
        if task == "classification":
            self.targets = np.asarray([labels[i] for i in ids], dtype=np.int8)
            self.valid = np.count_nonzero(self.targets, axis=1)
        elif training:
            self.targets = np.empty((len(ids), size, size), dtype=np.uint8)
        else:
            self.targets = []

        for index, image_id in enumerate(ids):
            with Image.open(image_path(root, image_id)) as image:
                original_size = image.height, image.width
                self.original_sizes.append(original_size)
                self.geometry.append(ImageGeometry(original_size, (size, size), (size, size), (0, 0)))
                self.pixels[index] = image.convert("RGB").resize((size, size), interpolation)
            if task == "segmentation":
                with Image.open(mask_path(root, image_id)) as mask:
                    if training:
                        self.targets[index] = mask.resize((size, size), Image.Resampling.NEAREST)
                    else:
                        self.targets.append(np.array(mask, dtype=np.uint8))
        if task == "segmentation" and training:
            self.valid = np.count_nonzero(self.targets != 255, axis=(1, 2))

    def batch(self, indices, flips, device, task, targets=True):
        inputs, truth = normalize_batch(self.pixels[indices], self.targets[indices] if targets else None,
                                       flips, device, task)
        return inputs, truth, [self.geometry[i] for i in indices]


def normalize_batch(pixels, targets, flips, device, task):
    x = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2).float()
    x.mul_(1 / 255)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    x.sub_(mean).div_(std)
    y = torch.from_numpy(targets).to(device) if targets is not None else None
    if flips.any():
        flip = torch.from_numpy(flips).to(device)
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        if y is not None and task == "segmentation":
            y = torch.where(flip[:, None, None], y.flip(-1), y)
    return x, y
