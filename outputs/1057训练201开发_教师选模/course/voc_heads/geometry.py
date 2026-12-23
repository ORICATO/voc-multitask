"""VOC label order and geometry shared by all three heads."""
from dataclasses import dataclass

import torch


VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)


@dataclass(frozen=True)
class ImageGeometry:
    """Sizes are (height, width); pad_xy is (left, top). Flip content before padding."""
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    canvas_size: tuple[int, int]
    pad_xy: tuple[int, int]
    flipped: bool = False

    def __post_init__(self):
        for size in (self.original_size, self.resized_size, self.canvas_size):
            if len(size) != 2 or any(not isinstance(n, int) or n < 1 for n in size):
                raise ValueError("Image sizes must be pairs of positive integers")
        if len(self.pad_xy) != 2 or any(not isinstance(n, int) or n < 0 for n in self.pad_xy):
            raise ValueError("pad_xy must contain non-negative integer offsets")
        left, top = self.pad_xy
        h, w = self.resized_size
        if left + w > self.canvas_size[1] or top + h > self.canvas_size[0]:
            raise ValueError("Content and padding must fit in the canvas")

    @classmethod
    def letterbox(cls, original_size, canvas_size=(512, 512), flipped=False):
        """Use for inputs resized with nearest integer dimensions and centered padding."""
        h, w = original_size
        ch, cw = canvas_size
        if min(h, w, ch, cw) < 1:
            raise ValueError("All dimensions must be positive")
        scale = min(ch / h, cw / w)
        rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
        return cls((h, w), (rh, rw), (ch, cw), ((cw - rw) // 2, (ch - rh) // 2), flipped)

    @staticmethod
    def _flip_boxes(boxes, width):
        x1, y1, x2, y2 = boxes.unbind(-1)
        return torch.stack((width - x2, y1, width - x1, y2), -1)

    def voc_boxes_to_canvas(self, boxes):
        """Map 1-based inclusive XML boxes to 0-based continuous canvas edges."""
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("Expected an [N, 4] tensor of VOC boxes")
        boxes = boxes.float()
        h, w = self.original_size
        rh, rw = self.resized_size
        left, top = self.pad_xy
        edges = boxes - boxes.new_tensor((1, 1, 0, 0))
        # Multiplying integer pixel coordinates before dividing preserves exact
        # boundaries (e.g. 282 * 512 / 282) used by FCOS range comparisons.
        edges = edges * boxes.new_tensor((rw, rh, rw, rh)) / boxes.new_tensor((w, h, w, h))
        if self.flipped:
            edges = self._flip_boxes(edges, rw)
        return edges + boxes.new_tensor((left, top, left, top))

    def boxes_to_original(self, boxes):
        """Clip canvas predictions to visible content and undo padding, flip and resize."""
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("Expected an [N, 4] tensor of canvas boxes")
        h, w = self.original_size
        rh, rw = self.resized_size
        left, top = self.pad_xy
        x1, y1, x2, y2 = boxes.float().unbind(-1)
        edges = torch.stack(((x1 - left).clamp(0, rw), (y1 - top).clamp(0, rh),
                             (x2 - left).clamp(0, rw), (y2 - top).clamp(0, rh)), -1)
        if self.flipped:
            edges = self._flip_boxes(edges, rw)
        return edges * edges.new_tensor((w, h, w, h)) / edges.new_tensor((rw, rh, rw, rh))

