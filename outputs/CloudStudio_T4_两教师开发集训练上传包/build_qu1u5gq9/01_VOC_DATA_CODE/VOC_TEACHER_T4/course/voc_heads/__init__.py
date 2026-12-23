"""Public API of the VOC multitask heads."""
from .classification import ClassificationHead
from .detection import DetectionHead
from .geometry import ImageGeometry, VOC_CLASSES
from .model import MultiTaskHeads
from .segmentation import SegmentationHead

__all__ = [
    "MultiTaskHeads", "ClassificationHead", "DetectionHead", "SegmentationHead",
    "ImageGeometry", "VOC_CLASSES",
]

