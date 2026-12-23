"""Three heads on one shared backbone's feature maps."""
from collections.abc import Sequence

import torch
from torch import nn

from .assignment import DEFAULT_BOUNDARIES
from .classification import ClassificationHead
from .detection import DetectionHead
from .geometry import ImageGeometry
from .segmentation import SegmentationHead


class MultiTaskHeads(nn.Module):
    """Call the backbone once outside this module; pass its four ordered feature maps."""

    def __init__(self, boundaries=DEFAULT_BOUNDARIES):
        super().__init__()
        self.classification = ClassificationHead()
        self.detection = DetectionHead(boundaries=boundaries)
        self.segmentation = SegmentationHead()

    def forward(self, features: Sequence[torch.Tensor], geometry: Sequence[ImageGeometry]):
        if not geometry or len(features) != 4:
            raise ValueError("Provide four feature maps C2–C5 and one geometry per image")
        h, w = geometry[0].canvas_size
        if h % 32 or w % 32 or any(g.canvas_size != (h, w) for g in geometry):
            raise ValueError("A batch requires a common canvas with sides divisible by 32")
        for stage, (feature, channels, stride) in enumerate(
                zip(features, (128, 256, 512, 1024), (4, 8, 16, 32)), start=2):
            expected = (len(geometry), channels, h // stride, w // stride)
            if tuple(feature.shape) != expected:
                raise ValueError(f"C{stage}: expected {expected}, got {tuple(feature.shape)}")
        return {
            "classification": self.classification(features[-1], geometry),
            "detection": self.detection(features),
            "segmentation": self.segmentation(features),
        }

    def compute_losses(self, outputs, targets, geometry: Sequence[ImageGeometry]):
        cls_logits = outputs["classification"]
        if len(targets) != cls_logits.shape[0] or len(geometry) != len(targets):
            raise ValueError("Provide one target and one geometry per image")
        device = cls_logits.device
        class_labels = torch.stack([t["class_labels"].to(device) for t in targets])
        masks = torch.stack([t["mask"].to(device) for t in targets])
        detection_targets = [{"labels": t["labels"].to(device), "boxes": t["boxes"].to(device)}
                             for t in targets]
        cls = self.classification.loss(cls_logits, class_labels)
        seg = self.segmentation.loss(outputs["segmentation"], masks, geometry)
        parts = self.detection.losses(outputs["detection"], detection_targets, geometry)
        det = parts["focal"] + parts["giou"] + parts["centerness"]
        return {"total": cls + det + seg, "classification": cls, "detection": det,
                "segmentation": seg, **parts}

    @torch.no_grad()
    def predict(self, outputs, geometry: Sequence[ImageGeometry], *, class_threshold=0.5,
                score_threshold=0.05, nms_iou=0.6):
        if len(geometry) != outputs["classification"].shape[0]:
            raise ValueError("Provide one geometry per image")
        probs, present = self.classification.predict(outputs["classification"], class_threshold)
        detections = self.detection.predict(outputs["detection"], geometry,
                                           score_threshold=score_threshold, nms_iou=nms_iou)
        masks = self.segmentation.predict(outputs["segmentation"], geometry)
        return [{"class_probabilities": probs[i], "class_present": present[i],
                 "mask": masks[i], **detection} for i, detection in enumerate(detections)]

