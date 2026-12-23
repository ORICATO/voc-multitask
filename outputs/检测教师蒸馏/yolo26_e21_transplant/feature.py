"""Online feature supervision at the three inputs to the official YOLO26l neck."""

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox
from ultralytics.utils.patches import imread


SIZE = 512
STRIDES = (8, 16, 32)
TAPS = (4, 6, 10)


class _RasterLetterBox(LetterBox):
    """Keep the geometry actually used by the pinned official image transform."""

    @staticmethod
    def _update_labels(labels, ratio, left, top):
        h, w = labels["img"].shape[:2]
        labels["raster"] = (left, top, round(w * ratio[0]), round(h * ratio[1]))
        return labels


def _image_path(sample):
    iid = sample["image_id"]
    if "image_path" in sample:
        path = Path(sample["image_path"])
    else:
        root = os.environ.get("VOC_DATASET")
        if not root:
            raise ValueError(f"{iid}: pass image_path or set VOC_DATASET to the course data root")
        folder = Path(root)
        if folder.name != "trainval_images":
            folder = folder / "trainval" / "trainval_images"
        path = folder / f"{iid}.jpg"
    if path.stem != iid:
        raise ValueError(f"{iid}: wrong source JPEG {path}")
    return path


@torch.no_grad()
def _teacher_maps(teacher, samples, device):
    letterbox = _RasterLetterBox((SIZE, SIZE), auto=False, stride=32)
    images, rasters = [], []
    for sample in samples:
        path = _image_path(sample)
        bgr = imread(str(path), flags=cv2.IMREAD_COLOR)
        geo = sample["geometry"]
        if (bgr is None or bgr.shape[:2] != geo.original_size
                or geo.canvas_size != (SIZE, SIZE)):
            raise ValueError(f"{path}: teacher source and student geometry disagree")
        if geo.flipped:
            bgr = cv2.flip(bgr, 1)
        framed = letterbox(labels={"img": bgr})
        images.append(framed["img"])
        sw, sh = reversed(geo.resized_size)
        rasters.append((*geo.pad_xy, sw, sh, *framed["raster"]))
    rgb = np.ascontiguousarray(np.stack(images)[..., ::-1].transpose(0, 3, 1, 2))
    x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).div_(255.)
    maps = []
    # In the released YOLO26l all backbone layers through C2PSA consume the preceding layer.
    for i, block in enumerate(teacher.model):
        x = block(x)
        if i in TAPS:
            maps.append(x)
        if i == TAPS[-1]:
            break
    if len(maps) != len(TAPS):
        raise ValueError("Missing YOLO26l neck inputs at backbone layers 4, 6, 10")
    return maps, x.new_tensor(rasters, dtype=torch.float32)


def _axis(centers, s_start, s_length, t_start, t_length, stride):
    # Student and teacher are both in the same original-image orientation for this view.
    mapped = (centers - s_start) * (t_length / s_length) + t_start
    # Both bilinear contributors must have centers in the teacher's content rectangle.
    first = (torch.ceil(t_start / stride - .5) + .5) * stride
    last = (torch.ceil((t_start + t_length) / stride - .5) - .5) * stride
    valid = ((centers >= s_start) & (centers < s_start + s_length)
             & (mapped >= first) & (mapped <= last))
    return 2 * mapped / SIZE - 1, valid


def _level_loss(student, teacher_map, rasters, stride):
    n = SIZE // stride
    if (student.shape != teacher_map.shape or student.ndim != 4
            or student.shape[-2:] != (n, n) or student.shape[0] != rasters.shape[0]):
        raise ValueError(f"Adapter output must match official stride-{stride} input: "
                         f"{tuple(student.shape)} versus {tuple(teacher_map.shape)}")
    centers = (torch.arange(n, device=student.device, dtype=torch.float32) + .5) * stride
    sx, sy, sw, sh, tx, ty, tw, th = rasters.split(1, dim=1)
    x, valid_x = _axis(centers, sx, sw, tx, tw, stride)
    y, valid_y = _axis(centers, sy, sh, ty, th, stride)
    grid = torch.stack(torch.broadcast_tensors(x[:, None, :], y[:, :, None]), dim=-1)
    target = F.grid_sample(teacher_map.float(), grid, mode="bilinear", align_corners=False)
    valid = (valid_x[:, None, :] & valid_y[:, :, None]).unsqueeze(1)
    count = (valid.sum() * target.shape[1]).clamp_min(1)
    rms = ((target.square() * valid).sum() / count).sqrt().clamp_min(.1)
    residual = (student.float() - target) / rms
    per_element = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none")
    return (per_element * valid).sum() / count


def feature_loss(teacher, samples, adapted):
    """Mean of the three valid-cell Smooth L1 losses in teacher RMS units.

    Samples use the course dataset's image_id and geometry (including flipped).
    Supply the original JPEG via image_path or the VOC_DATASET data root. A level
    without any valid center contributes zero. The frozen teacher stays in eval mode.
    """
    if teacher.training or len(adapted) != len(TAPS) or not samples:
        raise ValueError("Expected an eval-mode teacher, a nonempty batch and three adapted maps")
    device = adapted[0].device
    with torch.autocast(device_type=device.type, enabled=False):
        targets, rasters = _teacher_maps(teacher, samples, device)
        losses = [_level_loss(s, t, rasters, stride)
                  for s, t, stride in zip(adapted, targets, STRIDES)]
        return torch.stack(losses).mean()
