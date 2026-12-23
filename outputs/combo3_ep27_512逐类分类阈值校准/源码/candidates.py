"""FCOS decoding and stage-wise localization recall for a single image."""

from typing import NamedTuple

import torch

from voc_kd_inputs.voc_heads.assignment import STRIDES, make_points, valid_points
from voc_kd_inputs.voc_heads.detection import _classwise_nms, _flatten


_STAGES = ("raw_iou", "score_iou", "topk_iou", "nms_iou", "cap_iou")
_MAX_DETECTIONS = 100


class _CandidateLevel(NamedTuple):
    boxes: torch.Tensor
    scores: torch.Tensor
    valid_boxes: torch.Tensor


def _level_points(shapes, strides, device):
    if strides == STRIDES:
        points, _ = make_points(shapes, device)
        return points.split([height * width for height, width in shapes])
    grids = []
    for (height, width), stride in zip(shapes, strides):
        y = (torch.arange(height, dtype=torch.float32, device=device) + .5) * stride
        x = (torch.arange(width, dtype=torch.float32, device=device) + .5) * stride
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grids.append(torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1))
    return grids


def _box_iou(boxes, truth_boxes):
    top_left = torch.maximum(boxes[:, None, :2], truth_boxes[None, :, :2])
    bottom_right = torch.minimum(boxes[:, None, 2:], truth_boxes[None, :, 2:])
    intersection = (bottom_right - top_left).clamp_min(0).prod(dim=-1)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(dim=-1)
    truth_areas = (truth_boxes[:, 2:] - truth_boxes[:, :2]).prod(dim=-1)
    union = areas[:, None] + truth_areas[None, :] - intersection
    return torch.where(union > 0, intersection / union, 0)


def _best_iou(overlaps, eligible=None):
    if not overlaps.shape[0]:
        return overlaps.new_zeros(overlaps.shape[1])
    if eligible is not None:
        overlaps = overlaps.masked_fill(~eligible, 0)
    return overlaps.amax(dim=0)


class CandidateImage:
    """Cache valid-grid predictions to sweep thresholds on the same forward pass."""

    @torch.no_grad()
    def __init__(self, outputs, image_index, geo, strides=None):
        strides = STRIDES if strides is None else tuple(strides)
        if not outputs or len(outputs) != len(strides) or any(stride <= 0 for stride in strides):
            raise ValueError("each detection level needs one positive stride")
        if not 0 <= image_index < outputs[0].class_logits.shape[0]:
            raise IndexError("image_index is outside the detection batch")
        self.device = outputs[0].class_logits.device
        shapes = [output.class_logits.shape[-2:] for output in outputs]
        self.levels = []
        for output, grid in zip(outputs, _level_points(shapes, strides, self.device)):
            inside = valid_points(grid, geo)
            scores = (_flatten(output.class_logits)[image_index].sigmoid()
                      * _flatten(output.centerness_logits)[image_index].sigmoid()).sqrt()
            points = grid[inside]
            ltrb = _flatten(output.distances)[image_index, inside]
            boxes = geo.boxes_to_original(torch.cat((points - ltrb[:, :2],
                                                      points + ltrb[:, 2:]), dim=-1))
            valid_boxes = (boxes[:, 2:] > boxes[:, :2]).all(dim=1) & boxes.isfinite().all(dim=1)
            self.levels.append(_CandidateLevel(boxes, scores[inside], valid_boxes))

    @torch.no_grad()
    def run(self, score=.05, topk=1000, nms=.6, truth=None):
        """Return stock-ordered detections and maximum IoU at each stage per GT."""
        if not 0 <= score <= 1 or not 0 <= nms <= 1:
            raise ValueError("score and nms must be in [0, 1]")
        if not isinstance(topk, int) or topk < 0:
            raise ValueError("topk must be a non-negative integer")
        trace = truth is not None and truth["labels"].numel() > 0
        if trace:
            truth_labels = truth["labels"].to(device=self.device, dtype=torch.long)
            truth_boxes = truth["boxes"].to(device=self.device, dtype=torch.float32)

        all_boxes, all_scores, all_labels = [], [], []
        raw_best, score_best, candidate_overlaps = [], [], []
        for level in self.levels:
            over_threshold = level.scores > score
            locations, classes = torch.where(over_threshold)
            confidence = level.scores[locations, classes]
            if confidence.numel() > topk:
                confidence, top = confidence.topk(topk)
                locations, classes = locations[top], classes[top]
            # Invalid boxes still occupy per-level top-k slots in the stock decoder.
            valid = level.valid_boxes[locations]
            locations = locations[valid]
            all_boxes.append(level.boxes[locations])
            all_labels.append(classes[valid] + 1)
            all_scores.append(confidence[valid])
            if trace:
                overlaps = _box_iou(level.boxes, truth_boxes)
                overlaps = overlaps.masked_fill(~level.valid_boxes[:, None], 0)
                raw_best.append(_best_iou(overlaps))
                score_best.append(_best_iou(overlaps, over_threshold[:, truth_labels - 1]))
                candidate_overlaps.append(overlaps[locations])

        boxes, labels, scores = torch.cat(all_boxes), torch.cat(all_labels), torch.cat(all_scores)
        limit = len(scores) if trace else _MAX_DETECTIONS
        nms_keep = _classwise_nms(boxes, scores, labels, nms, limit)
        cap_keep = nms_keep[:_MAX_DETECTIONS]
        detections = {"boxes": boxes[cap_keep], "labels": labels[cap_keep],
                      "scores": scores[cap_keep]}
        if not trace:
            return detections, []

        same_class = labels[:, None] == truth_labels
        overlaps = torch.cat(candidate_overlaps)
        stage_values = torch.stack((
            torch.stack(raw_best).amax(dim=0),
            torch.stack(score_best).amax(dim=0),
            _best_iou(overlaps, same_class),
            _best_iou(overlaps[nms_keep], same_class[nms_keep]),
            _best_iou(overlaps[cap_keep], same_class[cap_keep]),
        ), dim=1)
        return detections, [dict(zip(_STAGES, row)) for row in stage_values.tolist()]
