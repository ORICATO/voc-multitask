"""VOC image-level multilabel classification from the C5 feature map."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import ImageGeometry, VOC_CLASSES


class ClassificationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(1024, len(VOC_CLASSES))

    def forward(self, c5: Tensor, geometry: Sequence[ImageGeometry]) -> Tensor:
        """Average C5 over the unpadded rectangle and return 20 raw logits."""
        if c5.ndim != 4 or c5.shape[1] != self.classifier.in_features:
            raise ValueError("Classification expects a [B, 1024, H5, W5] tensor")
        batch, _, height, width = c5.shape
        if len(geometry) != batch or not batch:
            raise ValueError("Provide one ImageGeometry per image in a nonempty batch")

        # Express rectangle edges in feature cell units. A boundary cell may
        # intersect only a fraction of the image, especially for narrow crops.
        rectangles = []
        for geo in geometry:
            left, top = geo.pad_xy
            h, w = geo.resized_size
            ch, cw = geo.canvas_size
            rectangles.append((left * width / cw, (left + w) * width / cw,
                               top * height / ch, (top + h) * height / ch))
        bounds = torch.tensor(rectangles, device=c5.device, dtype=torch.float32)
        left, right, top, bottom = bounds.split(1, dim=1)
        x = torch.arange(width, device=c5.device, dtype=torch.float32)
        y = torch.arange(height, device=c5.device, dtype=torch.float32)
        overlap_x = (torch.minimum(x + 1, right) - torch.maximum(x, left)).clamp_min(0)
        overlap_y = (torch.minimum(y + 1, bottom) - torch.maximum(y, top)).clamp_min(0)
        areas = overlap_y.unsqueeze(2) * overlap_x.unsqueeze(1)
        pooled = (c5 * areas.unsqueeze(1)).sum((2, 3)) / areas.sum((1, 2)).unsqueeze(1)
        return self.classifier(pooled.to(c5.dtype))

    def loss(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Mean BCE over raw VOC labels (+1 present, -1 absent, 0 difficult)."""
        if logits.ndim != 2 or logits.shape[1] != len(VOC_CLASSES) or labels.shape != logits.shape:
            raise ValueError("Classification logits and VOC labels must be matching [B, 20] tensors")
        allowed = labels.eq(0) | labels.eq(1)
        if labels.dtype == torch.bool or labels.is_complex():
            raise ValueError("Classification needs raw VOC labels -1, 0 and 1")
        if labels.is_signed():  # Comparing uint8 directly to -1 can also match 255.
            allowed |= labels.eq(-1)
        if not allowed.all():
            raise ValueError("Raw VOC classification labels must be -1, 0, or 1")
        labels = labels.to(logits.device)
        valid = labels.ne(0)
        total = F.binary_cross_entropy_with_logits(
            logits.float()[valid], labels[valid].eq(1).float(), reduction="sum"
        )
        return total / valid.sum().clamp_min(1)

    @torch.no_grad()
    def predict(self, logits: Tensor, threshold: float = 0.5) -> tuple[Tensor, Tensor]:
        """Return independent class probabilities and thresholded presence indicators."""
        if logits.ndim != 2 or logits.shape[1] != len(VOC_CLASSES):
            raise ValueError("Expected classification logits with shape [B, 20]")
        if not 0 <= threshold <= 1:
            raise ValueError("The probability threshold must be in [0, 1]")
        probabilities = logits.float().sigmoid()
        return probabilities, probabilities >= threshold
