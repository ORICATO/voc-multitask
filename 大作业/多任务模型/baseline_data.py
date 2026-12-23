"""Course VOC training/validation samples for the shared three-head baseline."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from voc_heads.geometry import ImageGeometry, VOC_CLASSES


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
_CLASS_IDS = {name: index for index, name in enumerate(VOC_CLASSES, start=1)}


def image_to_canvas(image, geometry):
    """Resize and normalize an RGB image, then pad with zero in normalized space."""
    rh, rw = geometry.resized_size
    rgb = image.convert("RGB").resize((rw, rh), Image.Resampling.BICUBIC)
    if geometry.flipped:
        rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    values = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
    values.sub_(_MEAN).div_(_STD)
    left, top = geometry.pad_xy
    canvas = values.new_zeros((3, *geometry.canvas_size))
    canvas[:, top:top + rh, left:left + rw] = values
    return canvas


def _read_class_labels(folder, ids):
    rows = {image_id: index for index, image_id in enumerate(ids)}
    labels = torch.full((len(ids), len(VOC_CLASSES)), -2, dtype=torch.int8)
    for column, name in enumerate(VOC_CLASSES):
        source = folder / f"{name}_trainval.txt"
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            image_id, raw_value = line.split()
            if image_id in rows:
                row = rows[image_id]
                value = int(raw_value)
                if value not in (-1, 0, 1) or labels[row, column] != -2:
                    raise ValueError(f"{source}: invalid or duplicate label for {image_id}")
                labels[row, column] = value
        missing = (labels[:, column] == -2).nonzero()
        if missing.numel():
            raise ValueError(f"{source}: missing label for {ids[missing[0].item()]}")
    return labels


def _read_boxes(source, original_size):
    xml = ElementTree.parse(source).getroot()
    xml_size = tuple(int(xml.findtext(f"size/{axis}")) for axis in ("height", "width"))
    if xml_size != original_size:
        raise ValueError(f"{source}: XML size {xml_size} differs from image {original_size}")
    boxes, labels = [], []
    for obj in xml.findall("object"):
        labels.append(_CLASS_IDS[obj.findtext("name")])
        boxes.append([int(obj.findtext(f"bndbox/{edge}"))
                      for edge in ("xmin", "ymin", "xmax", "ymax")])
    return (torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(labels, dtype=torch.long))


class VOCDataset(Dataset):
    """IDs must be drawn from course trainval. Validation also returns original GT."""

    def __init__(self, data_root, ids_file, *, training):
        data_root = Path(data_root)
        self.root = data_root / "trainval"
        self.ids = Path(ids_file).read_text(encoding="utf-8-sig").split()
        allowed = set((data_root / "split_trainval.txt").read_text(encoding="utf-8-sig").split())
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError(f"{ids_file}: expected nonempty, unique image IDs")
        unknown = set(self.ids) - allowed
        if unknown:
            raise ValueError(f"{ids_file}: image outside course trainval: {min(unknown)}")
        self.training = training
        self.class_labels = _read_class_labels(self.root / "trainval_classification", self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        with Image.open(self.root / "trainval_images" / f"{image_id}.jpg") as image:
            original_size = image.height, image.width
            flipped = self.training and torch.rand(()).item() < 0.5
            geometry = ImageGeometry.letterbox(original_size, flipped=flipped)
            canvas = image_to_canvas(image, geometry)

        voc_boxes, labels = _read_boxes(
            self.root / "trainval_annotations" / f"{image_id}.xml", original_size)
        target = {
            "id": image_id,
            "class_labels": self.class_labels[index],
            "boxes": geometry.voc_boxes_to_canvas(voc_boxes),
            "labels": labels,
        }
        with Image.open(self.root / "trainval_segmentations" / f"{image_id}.png") as mask:
            if mask.mode not in ("P", "L") or (mask.height, mask.width) != original_size:
                raise ValueError(f"{image_id}: expected original-size indexed segmentation mask")
            rh, rw = geometry.resized_size
            resized = mask.resize((rw, rh), Image.Resampling.NEAREST)
            if geometry.flipped:
                resized = resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            left, top = geometry.pad_xy
            canvas_mask = torch.full(geometry.canvas_size, 255, dtype=torch.uint8)
            canvas_mask[top:top + rh, left:left + rw] = torch.from_numpy(np.array(resized))
            target["mask"] = canvas_mask
            if not self.training:
                target["original_boxes"] = voc_boxes - voc_boxes.new_tensor((1, 1, 0, 0))
                target["original_labels"] = labels
                target["original_mask"] = torch.from_numpy(np.array(mask))
        return canvas, target, geometry


def collate_batch(samples):
    """Keep variable-size boxes and original masks separate for each image."""
    images, targets, geometry = zip(*samples)
    return torch.stack(images), list(targets), list(geometry)
