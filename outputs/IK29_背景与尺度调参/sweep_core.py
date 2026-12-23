"""Parameter edits and exact ranking reuse for the IK29 sweep."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "INIT-KD_ep29_提交分优化" / "course"))
from metrics import box_iou, voc_ap

BIAS_KEY = "heads.segmentation.classifier.bias"
SCALE_KEY = "heads.detection.scales"
ZERO = (0.0, 0.0, 0.0, 0.0, 0.0)


def background_mask(background, foreground, foreground_class):
    return torch.where(foreground > background, foreground_class, 0).to(torch.uint8)


def apply_parameters(state, bias_delta, scale_delta):
    bias, scales = state[BIAS_KEY], state[SCALE_KEY]
    if bias.shape != (21,) or scales.shape != (5,) or len(scale_delta) != 5:
        raise ValueError("Unexpected IK29 segmentation bias or FCOS scale shape")
    output = dict(state)
    if bias_delta:
        output[BIAS_KEY] = bias.clone()
        output[BIAS_KEY][0] += bias_delta
    if any(scale_delta):
        output[SCALE_KEY] = scales + scales.new_tensor(scale_delta)
    if not bool(torch.isfinite(output[BIAS_KEY]).all() and torch.isfinite(output[SCALE_KEY]).all()):
        raise ValueError("Parameter adjustments must be finite")
    if not bool((output[SCALE_KEY] > 0).all()):
        raise ValueError("FCOS regression scales must remain positive")
    return output


def prepare_ranked_ap(predictions, truth):
    """Cache best same-class GT matches before any particular score ordering."""
    cursors, pred_classes, gt_matches, target_classes = 0, [], [], []
    for row, gt in zip(predictions, truth, strict=True):
        labels, targets = np.asarray(row["labels"]), np.asarray(gt["labels"])
        matched = np.full(len(labels), -1, dtype=np.int64)
        if len(labels) and len(targets):
            iou = box_iou(row["boxes"], gt["boxes"])
            same = labels[:, None] == targets[None, :]
            iou[~same] = -1.0
            best = iou.argmax(1)
            valid = iou[np.arange(len(labels)), best] >= .50
            matched[valid] = cursors + best[valid]
        gt_matches.append(matched)
        pred_classes.append(labels)
        target_classes.append(targets)
        cursors += len(targets)
    matched, labels, targets = map(np.concatenate, (gt_matches, pred_classes, target_classes))
    return [
        (np.flatnonzero(labels == c), matched[labels == c], int(np.count_nonzero(targets == c)))
        for c in range(1, 21)
    ]


def ranked_ap(rankings, scores):
    """Score reranked boxes with the same stable VOC AP50 matching as metrics.py."""
    flat = np.concatenate(scores)
    class_ap = []
    for indices, matches, count in rankings:
        if count == 0 or len(indices) == 0:
            class_ap.append(0.0)
            continue
        order = np.argsort(-flat[indices], kind="stable")
        ordered = matches[order]
        valid = np.flatnonzero(ordered >= 0)
        _, first = np.unique(ordered[valid], return_index=True)
        tp = np.zeros(len(indices), dtype=np.int64)
        tp[valid[first]] = 1
        cumulative = np.cumsum(tp)
        class_ap.append(voc_ap(cumulative / count, cumulative / np.arange(1, len(tp) + 1)))
    return float(np.mean(class_ap))
