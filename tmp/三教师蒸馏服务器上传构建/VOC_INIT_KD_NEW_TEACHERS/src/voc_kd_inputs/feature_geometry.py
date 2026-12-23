"""Sparse FP32 sampling in the two models' actual image geometries."""

import torch
from torch.nn.functional import grid_sample


def aligned_grid(points, student_geometry, teacher_geometry, feature_size):
    """Map student canvas XY edges to FP32 grid_sample coordinates."""
    if student_geometry.original_size != teacher_geometry.original_size:
        raise ValueError("Both views must refer to the same original image")
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected an [N, 2] array of student canvas centers")
    student_left, student_top = student_geometry.pad_xy
    student_height, student_width = student_geometry.resized_size
    teacher_left, teacher_top = teacher_geometry.pad_xy
    teacher_height, teacher_width = teacher_geometry.resized_size
    canvas_height, canvas_width = teacher_geometry.canvas_size
    feature_height, feature_width = feature_size
    point_x, point_y = points.float().unbind(dim=1)
    u = (point_x - student_left) / student_width
    v = (point_y - student_top) / student_height
    inside = (0 <= u) & (u < 1) & (0 <= v) & (v < 1)
    if student_geometry.flipped != teacher_geometry.flipped:
        u = 1 - u
    x = u * teacher_width + teacher_left
    y = v * teacher_height + teacher_top

    sample_x = (torch.arange(feature_width, device=points.device, dtype=torch.float32) + .5)
    sample_y = (torch.arange(feature_height, device=points.device, dtype=torch.float32) + .5)
    sample_x *= canvas_width / feature_width
    sample_y *= canvas_height / feature_height
    content_x = sample_x[(teacher_left <= sample_x) & (sample_x < teacher_left + teacher_width)]
    content_y = sample_y[(teacher_top <= sample_y) & (sample_y < teacher_top + teacher_height)]
    if content_x.numel() and content_y.numel():
        inside &= ((x >= content_x[0]) & (x <= content_x[-1])
                   & (y >= content_y[0]) & (y <= content_y[-1]))
    else:
        inside.zero_()
    return torch.stack((2 * x / canvas_width - 1, 2 * y / canvas_height - 1), dim=-1), inside


def sample_teacher(feature, points, student_geometry, teacher_geometry):
    """Return selected [K, C] teacher vectors and the original [N] keep mask."""
    if feature.ndim != 3 or min(feature.shape) < 1:
        raise ValueError("Expected a nonempty [C, H, W] teacher feature")
    grid, keep = aligned_grid(points.to(feature.device), student_geometry, teacher_geometry, feature.shape[-2:])
    selected = grid[keep]
    if not len(selected):
        return feature.new_empty((0, feature.shape[0]), dtype=torch.float32), keep
    samples = grid_sample(feature[None].float(), selected[None, :, None], mode="bilinear",
                          align_corners=False)[0, :, :, 0].T
    return samples, keep
