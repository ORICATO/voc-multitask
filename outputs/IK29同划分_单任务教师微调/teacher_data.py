"""Reproduce the IK29 roster and cache the official input views in host RAM."""

import hashlib
import json
import random
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
COURSE = HERE.parent / "INIT-KD_ep29_提交分优化" / "course"
sys.path.insert(0, str(COURSE))

from voc_heads.geometry import ImageGeometry, VOC_CLASSES

COURSE_ROOT = Path("大作业")
REFERENCE_SPLIT = HERE.parent / "检测教师蒸馏/CloudStudio_T4/完整1258图教师/split.json"
TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
VIEWS = {"classification": (384, Image.Resampling.BICUBIC), "segmentation": (512, Image.Resampling.BILINEAR)}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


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


def split_roster(ids):
    if len(ids) != 1573 or len(set(ids)) != 1573:
        raise ValueError("Expected 1,573 unique course IDs")
    ordered = sorted(ids)
    random.Random(42).shuffle(ordered)
    cut = round(len(ordered) * .8)
    return ordered[:cut], ordered[cut:]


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
        labels = {image_id: int(label) for image_id, label in rows}
        if len(rows) != len(all_ids) or set(labels) != all_ids or not set(labels.values()) <= {-1, 0, 1}:
            raise ValueError(f"{path}: incomplete or invalid course classification labels")
        for image_id in ids:
            table[image_id].append(labels[image_id])
    return table


def load_truth(root, ids):
    labels, masks = [], []
    for image_id in ids:
        path = root / "INIT-KD_ep29_native" / "ground_truth_npz" / f"{image_id}.npz"
        with np.load(path, allow_pickle=False) as archive:
            labels.append(archive["class_labels"])
            masks.append(archive["mask"])
    return np.stack(labels), masks


def audit_split(root, destination=None):
    source = root / "VOCdataset" / "split_trainval.txt"
    archive = root / "INIT-KD_ep29_native"
    train, val = split_roster(read_ids(source))
    reference = read_json(REFERENCE_SPLIT)
    blind = read_ids(root / "VOCdataset" / "split_test.txt")
    if (train != reference["train"] or val != reference["validation"] or val != read_ids(archive / "ids.txt")
            or val != read_json(archive / "split_validation.json")["validation"]):
        raise ValueError("The reconstructed roster differs from IK29 or the complete roster")
    if len(blind) != 700 or len(set(blind)) != 700 or set(train + val) & set(blind):
        raise ValueError("The training/validation data overlap the 700 blind images")
    sha_train, sha_val = (hashlib.sha256(encode_ids(ids)).hexdigest() for ids in (train, val))
    if (sha_train, sha_val) != (TRAIN_SHA, VAL_SHA):
        raise ValueError("An ordered roster hash differs from the accepted IK29 split")
    labels = load_labels(root, train + val)
    if destination is not None:
        archived_labels, archived_masks = load_truth(root, val)
        if not np.array_equal(archived_labels, [labels[i] for i in val]):
            raise ValueError("Validation labels differ from the IK29 prediction archive")
        val_masks = dict(zip(val, archived_masks, strict=True))
        for image_id in train + val:
            with Image.open(image_path(root, image_id)) as image, Image.open(mask_path(root, image_id)) as mask:
                pixels = np.asarray(mask)
                if image.size != mask.size or pixels.ndim != 2 or not ((pixels <= 20) | (pixels == 255)).all():
                    raise ValueError(f"{image_id}: invalid course image/mask pair")
                if image_id in val_masks and not np.array_equal(pixels, val_masks[image_id]):
                    raise ValueError(f"{image_id}: mask differs from the archived IK29 truth")
                image.verify()
        destination.mkdir(parents=True, exist_ok=True)
        for name, ids in (("train_ids.txt", train), ("validation_ids.txt", val)):
            (destination / name).write_bytes(encode_ids(ids))
        save_json(destination / "数据核验.json", {
            "train_count": len(train), "validation_count": len(val), "blind_count": len(blind),
            "train_sha256": sha_train, "validation_sha256": sha_val, "input_roster_sha256": digest(source),
            "reference_split_sha256": digest(REFERENCE_SPLIT),
            "ik29_validation_archive_sha256": digest(archive / "split_validation.json"),
            "validation_truth_matches_ik29": True, "overlap": 0, "source": str(source),
        })
    return train, val, labels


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
