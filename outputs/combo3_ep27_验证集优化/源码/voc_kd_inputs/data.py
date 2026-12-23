"""VOC 1,573-image dataset: one sample carries all three task targets."""
import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .voc_heads import ImageGeometry, VOC_CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_classification(root):
    table = {}
    base = os.path.join(root, "trainval", "trainval_classification")
    for index, name in enumerate(VOC_CLASSES):
        path = os.path.join(base, f"{name}_trainval.txt")
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) != 2:
                    continue
                row = table.get(parts[0])
                if row is None:
                    row = table[parts[0]] = [0] * len(VOC_CLASSES)
                row[index] = int(parts[1])
    return table


def read_boxes(path):
    tree = ET.parse(path)
    boxes, labels = [], []
    for obj in tree.findall("object"):
        box = obj.find("bndbox")
        boxes.append([int(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        labels.append(VOC_CLASSES.index(obj.findtext("name")) + 1)
    return boxes, labels


class VOCMultiTask(Dataset):
    def __init__(self, root, ids, train, canvas=512, with_original=False):
        self.root = root
        self.ids = list(ids)
        self.train = train
        self.canvas = canvas
        self.with_original = with_original
        self.base = os.path.join(root, "trainval")
        self.classification = load_classification(root)
        self.rng = random.Random(12345)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        size = self.canvas
        image_path = os.path.join(self.base, "trainval_images", f"{image_id}.jpg")
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
            width, height = image.size
        flip = bool(self.train and self.rng.random() < 0.5)
        geometry = ImageGeometry.letterbox((height, width), (size, size), flipped=flip)
        rh, rw = geometry.resized_size
        left, top = geometry.pad_xy

        pixels = np.asarray(image.resize((rw, rh), Image.BILINEAR), dtype=np.float32)
        if flip:
            pixels = pixels[:, ::-1]
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        canvas[top:top + rh, left:left + rw] = pixels / 255.0
        canvas = (canvas - MEAN) / STD
        image_tensor = torch.from_numpy(canvas.transpose(2, 0, 1)).contiguous()

        mask_path = os.path.join(self.base, "trainval_segmentations", f"{image_id}.png")
        with Image.open(mask_path) as handle:
            segmentation = np.asarray(handle, dtype=np.uint8).copy()
            resized = np.asarray(handle.resize((rw, rh), Image.NEAREST), dtype=np.uint8).copy()
        if flip:
            resized = resized[:, ::-1]
        mask_canvas = np.full((size, size), 255, dtype=np.uint8)
        mask_canvas[top:top + rh, left:left + rw] = resized

        raw_boxes, raw_labels = read_boxes(
            os.path.join(self.base, "trainval_annotations", f"{image_id}.xml"))
        boxes = geometry.voc_boxes_to_canvas(
            torch.tensor(raw_boxes, dtype=torch.float32).reshape(-1, 4))
        labels = torch.tensor(raw_labels, dtype=torch.long)

        sample = {
            "image": image_tensor,
            "class_labels": torch.tensor(self.classification[image_id], dtype=torch.long),
            "boxes": boxes,
            "labels": labels,
            "mask": torch.from_numpy(mask_canvas),
            "geometry": geometry,
            "image_id": image_id,
            "original_size": (height, width),
        }
        if self.with_original:
            sample["original_boxes"] = geometry.boxes_to_original(boxes)
            sample["original_labels"] = labels.clone()
            sample["original_mask"] = torch.from_numpy(segmentation)
        return sample


def collate(batch):
    images = torch.stack([item["image"] for item in batch])
    targets = [{k: item[k] for k in ("class_labels", "boxes", "labels", "mask")} for item in batch]
    return images, targets, [item["geometry"] for item in batch], batch


def split_ids(root, seed=42, train_ratio=0.8):
    with open(os.path.join(root, "split_trainval.txt"), "r", encoding="utf-8-sig") as handle:
        ids = sorted(line.strip() for line in handle if line.strip())
    rng = random.Random(seed)
    rng.shuffle(ids)
    cut = round(len(ids) * train_ratio)
    return ids[:cut], ids[cut:]
