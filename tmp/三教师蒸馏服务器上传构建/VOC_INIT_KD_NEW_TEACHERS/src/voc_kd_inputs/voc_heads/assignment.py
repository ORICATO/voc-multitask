"""FCOS point generation and matching shared by training and the dataset audit."""

import math

import torch

from .geometry import ImageGeometry


STRIDES = (8, 16, 32, 64, 128)
DEFAULT_BOUNDARIES = (64, 128, 224, 320)


def make_points(shapes, device):
    """Make P3–P7 cell centers, flattening each (height, width) grid row by row."""
    if len(shapes) != len(STRIDES):
        raise ValueError("Expected five spatial shapes for P3 through P7")
    points, strides = [], []
    for (height, width), stride in zip(shapes, STRIDES):
        y = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) * stride
        x = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) * stride
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        level = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        points.append(level)
        strides.append(level.new_full((height * width,), stride))
    return torch.cat(points), torch.cat(strides)


def valid_points(points, geo: ImageGeometry):
    """Return locations in resized image content, using half-open canvas bounds."""
    left, top = geo.pad_xy
    height, width = geo.resized_size
    x, y = points.unbind(-1)
    return (x >= left) & (x < left + width) & (y >= top) & (y < top + height)


@torch.no_grad()
def assign_points(points, strides, valid, boxes, labels, boundaries=DEFAULT_BOUNDARIES):
    """Match canvas points to XML-order boxes and return pixel LTRB distances.

    Indices are -2 for padding, -1 for background and otherwise the input box
    index. Non-positive locations have zero regression targets. Labels index
    the same rows as boxes; classification targets can be gathered after matching.
    """
    count = points.shape[0]
    if points.shape != (count, 2) or strides.shape != (count,) or valid.shape != (count,):
        raise ValueError("Expected points [M,2], strides [M] and valid [M]")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or labels.shape != (boxes.shape[0],):
        raise ValueError("Expected boxes [N,4] and labels [N] in matching row order")
    if (len(boundaries) != len(STRIDES) - 1
            or not all(math.isfinite(b) for b in boundaries)
            or not all(a < b for a, b in zip((0, *boundaries), boundaries))):
        raise ValueError("FCOS needs four positive, finite, increasing boundaries")

    matches = torch.full((count,), -1, device=points.device, dtype=torch.long)
    matches.masked_fill_(~valid, -2)
    targets = points.new_zeros((count, 4), dtype=torch.float32)
    if count == 0 or boxes.shape[0] == 0:
        return matches, targets

    # Keep assignment geometry in float32 even when the head uses mixed precision.
    points = points.float()
    boxes = boxes.to(device=points.device, dtype=torch.float32)
    top_left = points[:, None] - boxes[None, :, :2]
    bottom_right = boxes[None, :, 2:] - points[:, None]
    distances = torch.cat((top_left, bottom_right), dim=-1)
    centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    inside_center = (points[:, None] - centers).abs().amax(dim=-1) < 1.5 * strides[:, None]
    # right=False gives (previous boundary, boundary], including the upper edge.
    level = torch.bucketize(distances.amax(dim=-1), points.new_tensor(boundaries), right=False)
    in_range = points.new_tensor(STRIDES)[level] == strides[:, None]
    eligible = (distances.amin(dim=-1) > 0) & inside_center & in_range & valid[:, None]

    areas = (boxes[:, 2:] - boxes[:, :2]).prod(dim=-1)
    min_area = areas.expand(count, -1).masked_fill(~eligible, torch.inf).amin(dim=1)
    positive = min_area.isfinite()
    # Equal VOC areas can differ slightly after scaling and subtracting canvas edges.
    # Keep the first XML row when the only difference is at float32 rounding scale.
    tolerance = 4 * torch.finfo(areas.dtype).eps * min_area
    smallest = eligible & ((areas[None, :] - min_area[:, None]).abs() <= tolerance[:, None])
    index = smallest.to(torch.int32).argmax(dim=1)
    matches = torch.where(positive, index, matches)
    selected = distances[torch.arange(count, device=points.device), index]
    return matches, torch.where(positive[:, None], selected, targets)
