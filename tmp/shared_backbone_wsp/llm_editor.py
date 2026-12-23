"""Fold a paired, closed-form patch correction into a frozen ConvNeXt V2 stem.

propose takes an intact multitask model and a callable yielding aligned,
model-normalized (clean, corrupt, geometry) image batches for ONE condition.
It returns four partial state dictionaries with full replacement tensors.

For row vectors x (corrupt patch) and r (clean minus corrupt patch), estimate
r = x D + a from calibration moments with a small ridge penalty on D. A
zero correction therefore has the same behavior as the original stem. For
original weights W and b, fold the correction into the convolution as
W_new = W + t W D.T and b_new = b + t W a. The four t values below are
fixed before evaluation. Both perturbations use this same estimator, with
separate paired calibration data. No task labels or task outputs are used.
"""

import torch
from torch import nn


_STRENGTHS = (0.25, 0.50, 0.75, 1.00)
_RIDGE_FRACTION = 0.01
_GRID_MAX = 32


def _find_stem(model):
    matches = [
        (name, layer)
        for name, layer in model.named_modules()
        if ".backbone.stem." in f".{name}."
        and isinstance(layer, nn.Conv2d)
        and layer.kernel_size == (4, 4)
        and layer.stride == (4, 4)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected a single backbone 4x4 stride-4 stem, found {len(matches)}")
    name, layer = matches[0]
    if (layer.in_channels != 3 or layer.groups != 1 or layer.bias is None
            or layer.padding != (0, 0) or layer.dilation != (1, 1)):
        raise ValueError("This estimator requires an unpadded dense RGB convolution with bias")
    if layer.weight.numel() + layer.bias.numel() > 10_000:
        raise ValueError("Stem exceeds the 10,000-parameter edit budget")
    return name, layer


def _grid_indices(start, end, phase, device):
    # Sample one patch per bin, rotating the offset across images to avoid
    # selecting a single fixed residue class on common padded image sizes.
    extent = end - start
    bins = min(_GRID_MAX, extent)
    ticks = torch.arange(bins, device=device)
    return start + ((ticks * 4 + phase) * extent) // (4 * bins)


def _read_patches(image, rows, columns):
    windows = image.unfold(1, 4, 4).unfold(2, 4, 4).permute(1, 2, 0, 3, 4)
    selected = windows[rows[:, None], columns[None, :]]
    return selected.reshape(-1, 48).to(device="cpu", dtype=torch.float64)


@torch.no_grad()
def propose(model, condition, pairs_factory):
    """Return {candidate: {full_weight_key: tensor, full_bias_key: tensor}}."""
    name, layer = _find_stem(model)
    gram = torch.zeros((48, 48), dtype=torch.float64)
    cross = torch.zeros_like(gram)
    sum_x = torch.zeros(48, dtype=torch.float64)
    sum_r = torch.zeros_like(sum_x)
    count = 0
    image_number = 0

    for clean, corrupt, geometry in pairs_factory():
        if clean.ndim != 4 or clean.shape != corrupt.shape or clean.shape[1] != 3:
            raise ValueError(f"Expected aligned [B,3,H,W] pairs for {condition!r}")
        if clean.device != corrupt.device:
            raise ValueError("Paired tensors must be on the same device")
        if geometry is not None and len(geometry) != len(clean):
            raise ValueError("Geometry must contain one entry per aligned pair")
        for index, (reference, observed) in enumerate(zip(clean, corrupt)):
            height, width = reference.shape[-2:]
            left = top = 0
            if geometry is not None:
                info = geometry[index]
                if tuple(info.canvas_size) != (height, width):
                    raise ValueError("Geometry canvas size differs from the paired input")
                left, top = info.pad_xy
                height, width = info.resized_size
                if (min(left, top, height, width) < 0
                        or top + height > reference.shape[-2]
                        or left + width > reference.shape[-1]):
                    raise ValueError("Invalid resized image bounds")
            # Keep patches fully inside the image on the original stem grid.
            row_start, row_end = (top + 3) // 4, (top + height) // 4
            col_start, col_end = (left + 3) // 4, (left + width) // 4
            if row_end <= row_start or col_end <= col_start:
                continue
            rows = _grid_indices(row_start, row_end, image_number % 4, clean.device)
            columns = _grid_indices(col_start, col_end, (image_number // 4) % 4, clean.device)
            x = _read_patches(observed, rows, columns)
            residual = _read_patches(reference, rows, columns) - x
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, residual)
            sum_x += x.sum(dim=0)
            sum_r += residual.sum(dim=0)
            count += x.shape[0]
            image_number += 1

    if count < 2:
        raise ValueError(f"Insufficient paired calibration patches for {condition!r}")
    mean_x = sum_x / count
    mean_r = sum_r / count
    covariance = gram / count - torch.outer(mean_x, mean_x)
    cross_covariance = cross / count - torch.outer(mean_x, mean_r)
    if not torch.isfinite(covariance).all() or not torch.isfinite(cross_covariance).all():
        raise ValueError("Calibration produced nonfinite patch moments")
    ridge = _RIDGE_FRACTION * covariance.diagonal().mean().clamp_min(1e-8)
    covariance.diagonal().add_(ridge)
    transform = torch.linalg.solve(covariance, cross_covariance)
    offset = mean_r - mean_x @ transform

    weight = layer.weight.detach().to(device="cpu", dtype=torch.float64)
    bias = layer.bias.detach().to(device="cpu", dtype=torch.float64)
    flat = weight.flatten(1)
    delta_weight = (flat @ transform.T).reshape_as(weight)
    delta_bias = flat @ offset
    return {
        f"patch_ridge_{round(t * 100):03d}": {
            f"{name}.weight": (weight + t * delta_weight).float().contiguous(),
            f"{name}.bias": (bias + t * delta_bias).float().contiguous(),
        }
        for t in _STRENGTHS
    }
