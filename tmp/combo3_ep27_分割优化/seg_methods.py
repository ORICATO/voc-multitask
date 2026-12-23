"""Segmentation-only ablations for the frozen ep27 multitask student."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from voc_kd_inputs.data import MEAN, STD
from voc_kd_inputs.voc_heads import ImageGeometry


FOCUS_IDS = (9, 18, 20)  # chair, sofa, tvmonitor


def lovasz_softmax(logits, labels, ignore=255):
    """Batch-averaged present-class Lovasz surrogate on the valid input pixels."""
    valid = labels.ne(ignore)
    if not valid.any():
        return logits.sum() * 0.
    classes = labels[valid]
    probabilities = logits.float().softmax(dim=1).movedim(1, -1)[valid]
    losses = []
    for category in classes.unique().tolist():
        foreground = classes.eq(category).to(probabilities.dtype)
        errors, order = (foreground - probabilities[:, category]).abs().sort(descending=True, stable=True)
        sorted_fg = foreground[order]
        size = sorted_fg.sum()
        intersection = size - sorted_fg.cumsum(0)
        union = size + (1 - sorted_fg).cumsum(0)
        jaccard = 1 - intersection / union
        weights = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
        losses.append(torch.dot(errors, weights))
    return torch.stack(losses).mean()


def lovasz_on_canvas(logits, masks, geometry, ignore=255):
    labels = masks.clone()
    for row, geo in zip(labels, geometry, strict=True):
        x, y = geo.pad_xy
        h, w = geo.resized_size
        row[:y].fill_(ignore)
        row[y + h:].fill_(ignore)
        row[:, :x].fill_(ignore)
        row[:, x + w:].fill_(ignore)
    scores = F.interpolate(logits.float(), size=labels.shape[-2:], mode="bilinear", align_corners=False)
    return lovasz_softmax(scores, labels, ignore=ignore)


def crop_window(mask):
    """Find a contextual crop around small chair/TV or a compact chair-sofa pair."""
    h, w = mask.shape
    supports = {c: np.nonzero(mask == c) for c in FOCUS_IDS}
    small = []
    for category, (ys, xs) in supports.items():
        if 16 <= xs.size <= .20 * h * w:
            small.append((xs.size, category, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    if not small:
        return None
    _, _, (x0, y0, x1, y1) = min(small)
    chair, sofa = supports[9], supports[18]
    if chair[0].size and sofa[0].size:
        y_all = np.concatenate((chair[0], sofa[0]))
        x_all = np.concatenate((chair[1], sofa[1]))
        bounds = (int(x_all.min()), int(y_all.min()), int(x_all.max()) + 1, int(y_all.max()) + 1)
        if (bounds[2] - bounds[0]) <= .55 * w and (bounds[3] - bounds[1]) <= .55 * h:
            x0, y0, x1, y1 = bounds
    crop_w = min(w, max(math.ceil(w * .50), math.ceil((x1 - x0) * 1.65)))
    crop_h = min(h, max(math.ceil(h * .50), math.ceil((y1 - y0) * 1.65)))
    if crop_w * crop_h >= .80 * w * h:
        return None
    left = min(max((x0 + x1 - crop_w) // 2, 0), w - crop_w)
    top = min(max((y0 + y1 - crop_h) // 2, 0), h - crop_h)
    return left, top, left + crop_w, top + crop_h


def prepare_seg_view(image, mask, *, flipped=False, size=512):
    """Use the course letterbox, RGB transform and nearest-neighbor mask transform."""
    if image.size != mask.size:
        raise ValueError("RGB image and mask dimensions differ")
    geo = ImageGeometry.letterbox((image.height, image.width), (size, size), flipped=flipped)
    h, w = geo.resized_size
    left, top = geo.pad_xy
    rgb = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    labels = np.asarray(mask.resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8)
    if flipped:
        rgb = rgb[:, ::-1]
        labels = labels[:, ::-1]
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[top:top + h, left:left + w] = rgb / 255.
    target = np.full((size, size), 255, dtype=np.uint8)
    target[top:top + h, left:left + w] = labels
    image_tensor = torch.from_numpy(((canvas - MEAN) / STD).transpose(2, 0, 1)).contiguous()
    return image_tensor, torch.from_numpy(target), geo


def local_mask_gate(scores, native_mask, restore_budget, box_support, *, radius, margin=.20):
    """Restore at most the foreground prior near confident same-class evidence."""
    output = scores.argmax(0).to(torch.uint8)
    front_scores, front_classes = scores[1:].max(0)
    difference = scores[0] - front_scores
    boundary = (output == 0) & (difference <= margin)
    for category in FOCUS_IDS:
        selected = boundary & front_classes.eq(category - 1) & difference.lt(restore_budget[category - 1])
        seeds = native_mask.eq(category)[None, None].to(scores.dtype)
        neighbor = F.max_pool2d(seeds, kernel_size=2 * radius + 1, stride=1, padding=radius)[0, 0]
        support = box_support[category].ge(.50) | neighbor.gt(0)
        output[selected & support] = category
    return output
