"""FCOS on P3–P7 for the twenty foreground classes of Pascal VOC."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .assignment import DEFAULT_BOUNDARIES, STRIDES, assign_points, make_points, valid_points


class LevelOutput(NamedTuple):
    class_logits: torch.Tensor       # B x 20 x H x W, foreground classes only
    distances: torch.Tensor          # B x 4 x H x W, left/top/right/bottom in canvas pixels
    centerness_logits: torch.Tensor  # B x 1 x H x W


def _tower():
    layers = []
    for _ in range(4):
        layers.extend((nn.Conv2d(128, 128, 3, padding=1, bias=False),
                       nn.GroupNorm(32, 128), nn.ReLU(inplace=True)))
    return nn.Sequential(*layers)


def _flatten(feature):
    return feature.flatten(2).transpose(1, 2).float()


def _target_tensors(target, device):
    boxes, labels = target["boxes"], target["labels"]
    if boxes.ndim != 2 or boxes.shape[1] != 4 or labels.shape != (boxes.shape[0],):
        raise ValueError("expected boxes [N, 4] and labels [N] with one class per box")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool or labels.is_quantized:
        raise ValueError("labels must have an integer dtype and contain VOC class IDs 1 through 20")
    if boxes.is_complex():
        raise ValueError("boxes must contain real XYXY coordinates")
    boxes = boxes.to(device=device, dtype=torch.float32)
    labels = labels.to(device=device, dtype=torch.long)
    if ((labels < 1) | (labels > 20)).any():
        raise ValueError("labels must contain VOC class IDs 1 through 20")
    if not (boxes.isfinite().all() & (boxes[:, 2:] > boxes[:, :2]).all()):
        raise ValueError("boxes must have finite XYXY coordinates with x1 < x2 and y1 < y2")
    return boxes, labels


def _centerness(distances):
    left, top, right, bottom = distances.unbind(dim=-1)
    horizontal = torch.minimum(left, right) / torch.maximum(left, right).clamp_min(1e-7)
    vertical = torch.minimum(top, bottom) / torch.maximum(top, bottom).clamp_min(1e-7)
    return (horizontal * vertical).sqrt()


def _giou_loss(prediction, target):
    """Aligned LTRB boxes share the origin, the FCOS sample point."""
    intersection = torch.minimum(prediction, target)
    enclosure = torch.maximum(prediction, target)

    def area(offsets):
        return (offsets[:, 0] + offsets[:, 2]) * (offsets[:, 1] + offsets[:, 3])

    intersection_area = area(intersection)
    union_area = area(prediction) + area(target) - intersection_area
    enclosure_area = area(enclosure)
    return (1 - intersection_area / union_area.clamp_min(1e-7)
            + (enclosure_area - union_area) / enclosure_area.clamp_min(1e-7))


def _classwise_nms(boxes, scores, labels, threshold, max_detections):
    """Follow global score order, suppressing overlaps within each class."""
    order = scores.argsort(descending=True, stable=True)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
    selected = []
    while order.numel() and len(selected) < max_detections:
        index, rest = order[:1], order[1:]
        selected.append(index)
        if not rest.numel() or len(selected) == max_detections:
            break
        top_left = torch.maximum(boxes[index, :2], boxes[rest, :2])
        bottom_right = torch.minimum(boxes[index, 2:], boxes[rest, 2:])
        intersection = (bottom_right - top_left).clamp_min(0).prod(dim=1)
        union = areas[index] + areas[rest] - intersection
        suppressed = (labels[rest] == labels[index]) & (intersection > threshold * union)
        order = rest[~suppressed]
    return torch.cat(selected) if selected else order


class DetectionHead(nn.Module):
    """Consume backbone features C2–C5, returning five :class:`LevelOutput` objects."""

    def __init__(self, boundaries=DEFAULT_BOUNDARIES):
        super().__init__()
        self.boundaries = tuple(boundaries)
        self.lateral = nn.ModuleList(nn.Conv2d(channels, 128, 1) for channels in (256, 512, 1024))
        self.smooth = nn.ModuleList(nn.Conv2d(128, 128, 3, padding=1) for _ in range(3))
        self.p6 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
        self.p7 = nn.Conv2d(128, 128, 3, stride=2, padding=1)

        self.class_tower = _tower()
        self.box_tower = _tower()
        self.classifier = nn.Conv2d(128, 20, 3, padding=1)
        self.regressor = nn.Conv2d(128, 4, 3, padding=1)
        self.center = nn.Conv2d(128, 1, 3, padding=1)
        self.scales = nn.Parameter(torch.ones(len(STRIDES)))
        for layer in (self.class_tower, self.box_tower, self.classifier, self.regressor, self.center):
            for conv in layer.modules():
                if isinstance(conv, nn.Conv2d):
                    nn.init.normal_(conv.weight, std=.01)
                    if conv.bias is not None:
                        nn.init.zeros_(conv.bias)
        nn.init.constant_(self.classifier.bias, math.log(.01 / .99))

    def forward(self, features):
        if len(features) != 4:
            raise ValueError("DetectionHead expects C2, C3, C4 and C5 in that order")
        lateral = [layer(feature) for layer, feature in zip(self.lateral, features[1:])]
        for i in (1, 0):
            lateral[i] = lateral[i] + F.interpolate(lateral[i + 1], size=lateral[i].shape[-2:],
                                                     mode="nearest")
        pyramid = [conv(feature) for conv, feature in zip(self.smooth, lateral)]
        p6 = self.p6(pyramid[-1])
        pyramid.extend((p6, self.p7(F.relu(p6))))

        outputs = []
        for level, feature in enumerate(pyramid):
            cls_feature = self.class_tower(feature)
            reg_feature = self.box_tower(feature)
            raw_distances = self.regressor(reg_feature).float() * self.scales[level].float()
            distances = F.softplus(raw_distances).clamp_min(1e-6) * STRIDES[level]
            outputs.append(LevelOutput(self.classifier(cls_feature), distances, self.center(reg_feature)))
        return tuple(outputs)

    def losses(self, outputs, targets, geometry):
        """Return batch-positive-normalized focal/BCE and centerness-weighted GIoU."""
        shapes = [output.class_logits.shape[-2:] for output in outputs]
        points, strides = make_points(shapes, outputs[0].class_logits.device)
        logits = torch.cat([_flatten(output.class_logits) for output in outputs], dim=1)
        distances = torch.cat([_flatten(output.distances) for output in outputs], dim=1)
        centers = torch.cat([_flatten(output.centerness_logits) for output in outputs], dim=1).squeeze(-1)
        if len(targets) != logits.shape[0] or len(geometry) != logits.shape[0]:
            raise ValueError("each image needs one target dictionary and one geometry")

        cls_targets = torch.zeros_like(logits)
        batch_matches, batch_distances = [], []
        for image, (target, geo) in enumerate(zip(targets, geometry)):
            boxes, labels = _target_tensors(target, points.device)
            matched, offsets = assign_points(points, strides, valid_points(points, geo), boxes,
                                             labels, boundaries=self.boundaries)
            pos_locations = torch.where(matched >= 0)[0]
            cls_targets[image, pos_locations, labels[matched[pos_locations]] - 1] = 1.
            batch_matches.append(matched)
            batch_distances.append(offsets)

        matches = torch.stack(batch_matches)
        valid = matches != -2
        positive = matches >= 0
        normalizer = positive.sum().clamp_min(1)
        logits, cls_targets = logits[valid], cls_targets[valid]
        cross_entropy = F.binary_cross_entropy_with_logits(logits, cls_targets, reduction="none")
        is_foreground = cls_targets.bool()
        wrong_probability = torch.where(is_foreground, (-logits).sigmoid(), logits.sigmoid())
        alpha = torch.where(is_foreground, .25, .75)
        focal = (alpha * wrong_probability.square() * cross_entropy).sum() / normalizer

        target_offsets = torch.stack(batch_distances)[positive]
        center_targets = _centerness(target_offsets)
        giou = (_giou_loss(distances[positive], target_offsets) * center_targets).sum()
        giou = giou / center_targets.sum().clamp_min(1e-7)
        center_bce = F.binary_cross_entropy_with_logits(centers[positive], center_targets, reduction="sum")
        return {"focal": focal, "giou": giou, "centerness": center_bce / normalizer}

    @torch.no_grad()
    def predict(self, outputs, geometry, score_threshold=.05, nms_iou=.6):
        """Return up to 100 detections per image, in original continuous XYXY coordinates."""
        if not (0 <= score_threshold <= 1 and 0 <= nms_iou <= 1):
            raise ValueError("score_threshold and nms_iou must be in [0, 1]")
        if len(geometry) != outputs[0].class_logits.shape[0]:
            raise ValueError("each image needs one geometry")
        shapes = [level.class_logits.shape[-2:] for level in outputs]
        points, _ = make_points(shapes, outputs[0].class_logits.device)
        level_points = points.split([h * w for h, w in shapes])
        scores = [(_flatten(level.class_logits).sigmoid()
                   * _flatten(level.centerness_logits).sigmoid()).sqrt() for level in outputs]
        offsets = [_flatten(level.distances) for level in outputs]

        results = []
        for image, geo in enumerate(geometry):
            all_boxes, all_scores, all_labels = [], [], []
            for grid, level_scores, level_offsets in zip(level_points, scores, offsets):
                image_scores = level_scores[image]
                candidates = (image_scores > score_threshold) & valid_points(grid, geo)[:, None]
                locations, classes = torch.where(candidates)
                candidate_scores = image_scores[locations, classes]
                if candidate_scores.numel() > 1000:
                    candidate_scores, top = candidate_scores.topk(1000)
                    locations, classes = locations[top], classes[top]
                xy = grid[locations]
                ltrb = level_offsets[image, locations]
                all_boxes.append(torch.cat((xy - ltrb[:, :2], xy + ltrb[:, 2:]), dim=-1))
                all_labels.append(classes + 1)
                all_scores.append(candidate_scores)

            boxes = geo.boxes_to_original(torch.cat(all_boxes))
            confidence, labels = torch.cat(all_scores), torch.cat(all_labels)
            valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1) & boxes.isfinite().all(dim=1)
            boxes, labels, confidence = boxes[valid], labels[valid], confidence[valid]
            keep = _classwise_nms(boxes, confidence, labels, nms_iou, 100)
            results.append({"boxes": boxes[keep], "labels": labels[keep], "scores": confidence[keep]})
        return results
