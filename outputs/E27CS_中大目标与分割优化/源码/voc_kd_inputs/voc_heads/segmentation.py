"""Multi-scale decoder for VOC semantic segmentation."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import ImageGeometry, VOC_CLASSES


class SegmentationHead(nn.Module):
    num_classes = len(VOC_CLASSES) + 1  # Index 0 is background.
    ignore_index = 255

    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(c, 128, 1) for c in (128, 256, 512, 1024))
        self.fuse = nn.Sequential(nn.Conv2d(4 * 128, 128, 1), nn.ReLU())
        self.classifier = nn.Conv2d(128, self.num_classes, 1)

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        """Fuse ordered C2, C3, C4 and C5 at C2 resolution."""
        if len(features) != len(self.projections):
            raise ValueError("Provide the four features (C2, C3, C4, C5)")
        size = features[0].shape[-2:]
        projected = []
        for feature, project in zip(features, self.projections):
            level = project(feature)
            if level.shape[-2:] != size:
                level = F.interpolate(level, size=size, mode="bilinear", align_corners=False)
            projected.append(level)
        return self.classifier(self.fuse(torch.cat(projected, dim=1)))

    def _check_batch(self, logits: Tensor, geometry: Sequence[ImageGeometry]) -> None:
        if logits.ndim != 4 or logits.shape[1] != self.num_classes:
            raise ValueError("Expected segmentation logits with shape [B, 21, H2, W2]")
        if logits.shape[0] != len(geometry) or not len(geometry):
            raise ValueError("Provide one ImageGeometry per image in a nonempty batch")

    def loss(self, logits: Tensor, masks: Tensor, geometry: Sequence[ImageGeometry]) -> Tensor:
        """Average canvas-space cross entropy over annotated, unpadded pixels."""
        self._check_batch(logits, geometry)
        if masks.ndim != 3 or masks.shape[0] != logits.shape[0]:
            raise ValueError("Expected a batch of canvas masks with shape [B, H, W]")
        if masks.dtype == torch.bool or masks.is_floating_point() or masks.is_complex():
            raise ValueError("Canvas masks must contain integer class indices")
        canvas = masks.shape[-2:]
        masks = masks.to(device=logits.device)
        targets = torch.full(masks.shape, self.ignore_index, dtype=torch.long, device=logits.device)
        for i, geo in enumerate(geometry):
            if geo.canvas_size != canvas:
                raise ValueError("Mask dimensions must match every image canvas")
            left, top = geo.pad_xy
            h, w = geo.resized_size
            region = (i, slice(top, top + h), slice(left, left + w))
            targets[region] = masks[region]
        scores = F.interpolate(logits.float(), size=canvas, mode="bilinear", align_corners=False)
        total = F.cross_entropy(scores, targets, ignore_index=self.ignore_index, reduction="sum")
        return total / targets.ne(self.ignore_index).sum().clamp_min(1)

    @torch.no_grad()
    def predict(self, logits: Tensor, geometry: Sequence[ImageGeometry]) -> list[Tensor]:
        """Return each original image's class-index mask as uint8."""
        self._check_batch(logits, geometry)
        masks = []
        for sample, geo in zip(logits, geometry):
            scores = F.interpolate(sample[None].float(), size=geo.canvas_size,
                                   mode="bilinear", align_corners=False)
            left, top = geo.pad_xy
            h, w = geo.resized_size
            content = scores[:, :, top:top + h, left:left + w]
            if geo.flipped:
                content = content.flip(-1)
            restored = F.interpolate(content, size=geo.original_size,
                                     mode="bilinear", align_corners=False)
            masks.append(restored[0].argmax(dim=0).to(torch.uint8))
        return masks
