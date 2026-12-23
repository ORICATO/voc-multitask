"""Model variants initialized from the strictly loaded stock Combo3 checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F

from voc_kd_inputs.voc_heads.assignment import STRIDES, make_points, valid_points
from voc_kd_inputs.voc_heads.detection import (
    DetectionHead,
    LevelOutput,
    _centerness,
    _flatten,
    _giou_loss,
    _target_tensors,
)
from voc_kd_inputs.voc_heads.segmentation import SegmentationHead


class RefinedSegmentationHead(SegmentationHead):
    """Augment the original C2-resolution logits with a spatial residual."""

    def __init__(self, stock):
        nn.Module.__init__(self)
        for name, module in stock.named_children():
            self.add_module(name, module)

        channels = self.projections[0].in_channels
        weight = self.classifier.weight
        self.refinement = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.ReLU(),
            nn.Conv2d(channels, self.num_classes, 1),
        ).to(device=weight.device, dtype=weight.dtype)
        nn.init.zeros_(self.refinement[-1].weight)
        nn.init.zeros_(self.refinement[-1].bias)
        self.train(stock.training)

    def forward(self, features):
        return super().forward(features) + self.refinement(features[0])


def _expanded_points(shapes, device):
    stock_points, stock_strides = make_points(shapes[1:], device)
    height, width = shapes[0]
    stride = P2DetectionHead.strides[0]
    y = (torch.arange(height, dtype=torch.float32, device=device) + .5) * stride
    x = (torch.arange(width, dtype=torch.float32, device=device) + .5) * stride
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    p2_points = torch.stack((xx.flatten(), yy.flatten()), dim=1)
    p2_strides = stock_strides.new_full((height * width,), stride)
    return torch.cat((p2_points, stock_points)), torch.cat((p2_strides, stock_strides))


@torch.no_grad()
def _assign_expanded_points(points, point_strides, valid, boxes, strides, boundaries):
    """Apply the stock FCOS center sampling and XML-order tie rule over six levels."""
    matches = torch.full((len(points),), -1, device=points.device, dtype=torch.long)
    matches.masked_fill_(~valid, -2)
    targets = points.new_zeros((len(points), 4))
    if not len(boxes):
        return matches, targets

    top_left = points[:, None] - boxes[None, :, :2]
    bottom_right = boxes[None, :, 2:] - points[:, None]
    distances = torch.cat((top_left, bottom_right), dim=-1)
    centers = (boxes[:, :2] + boxes[:, 2:]) * .5
    inside_center = (points[:, None] - centers).abs().amax(dim=-1) < 1.5 * point_strides[:, None]
    levels = torch.bucketize(distances.amax(dim=-1), points.new_tensor(boundaries), right=False)
    in_range = points.new_tensor(strides)[levels] == point_strides[:, None]
    eligible = (distances.amin(dim=-1) > 0) & inside_center & in_range & valid[:, None]

    areas = (boxes[:, 2:] - boxes[:, :2]).prod(dim=-1)
    min_area = areas.expand(len(points), -1).masked_fill(~eligible, torch.inf).amin(dim=1)
    positive = min_area.isfinite()
    tolerance = 4 * torch.finfo(areas.dtype).eps * min_area
    smallest = eligible & ((areas[None, :] - min_area[:, None]).abs() <= tolerance[:, None])
    index = smallest.to(torch.int32).argmax(dim=1)
    matches = torch.where(positive, index, matches)
    selected = distances[torch.arange(len(points), device=points.device), index]
    return matches, torch.where(positive[:, None], selected, targets)


class P2DetectionHead(DetectionHead):
    """Prepend P2 using its own C2 adapter and scale, with shared FCOS towers."""

    strides = (4, *STRIDES)

    def __init__(self, stock):
        nn.Module.__init__(self)
        self.boundaries = (32, *stock.boundaries)
        for name, module in stock.named_children():
            self.add_module(name, module)
        self.scales = stock.scales
        self.p2_scale = nn.Parameter(self.scales.new_ones(()))
        weight = self.classifier.weight
        self.p2_adapter = nn.Conv2d(
            128, self.classifier.in_channels, 3, padding=1,
            device=weight.device, dtype=weight.dtype,
        )
        self.train(stock.training)

    def forward(self, features):
        existing = super().forward(features)
        p2 = self.p2_adapter(features[0])
        cls_feature = self.class_tower(p2)
        reg_feature = self.box_tower(p2)
        raw_distances = self.regressor(reg_feature).float() * self.p2_scale.float()
        distances = F.softplus(raw_distances).clamp_min(1e-6) * self.strides[0]
        extra = LevelOutput(self.classifier(cls_feature), distances, self.center(reg_feature))
        return (extra, *existing)

    def losses(self, outputs, targets, geometry):
        """Use the stock FCOS loss reductions with six-level training targets."""
        shapes = [output.class_logits.shape[-2:] for output in outputs]
        points, point_strides = _expanded_points(shapes, outputs[0].class_logits.device)
        logits = torch.cat([_flatten(output.class_logits) for output in outputs], dim=1)
        distances = torch.cat([_flatten(output.distances) for output in outputs], dim=1)
        centers = torch.cat([_flatten(output.centerness_logits) for output in outputs], dim=1).squeeze(-1)
        if len(targets) != logits.shape[0] or len(geometry) != logits.shape[0]:
            raise ValueError("each image needs one target dictionary and one geometry")

        cls_targets = torch.zeros_like(logits)
        batch_matches, batch_distances = [], []
        for image, (target, geo) in enumerate(zip(targets, geometry)):
            boxes, labels = _target_tensors(target, points.device)
            matched, offsets = _assign_expanded_points(
                points, point_strides, valid_points(points, geo), boxes, self.strides, self.boundaries,
            )
            locations = torch.where(matched >= 0)[0]
            cls_targets[image, locations, labels[matched[locations]] - 1] = 1.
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
        from candidates import CandidateImage

        if len(geometry) != outputs[0].class_logits.shape[0]:
            raise ValueError("each image needs one geometry")
        return [
            CandidateImage(outputs, image, geo, self.strides).run(score=score_threshold, nms=nms_iou)[0]
            for image, geo in enumerate(geometry)
        ]


def add_variant(model, name):
    """Install a variant after loading the stock checkpoint and before creating an optimizer."""
    if name == "seg_refine":
        model.heads.segmentation = RefinedSegmentationHead(model.heads.segmentation)
    elif name == "det_p2":
        model.heads.detection = P2DetectionHead(model.heads.detection)
    elif name != "det_640":
        raise ValueError(f"Unknown experiment variant: {name}")
    return model
