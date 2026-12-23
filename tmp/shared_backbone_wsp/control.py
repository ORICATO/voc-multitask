"""Fixed controls hand-specified for the main experiment and transcribed by the assistant."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


STRENGTHS = (0.25, 0.5, 0.75, 1.0)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def propose(model, condition, pairs_factory) -> dict[str, dict[str, Tensor]]:
    """Return absolute CPU float32 replacements. The fixed control uses no example pairs."""
    layer_name = "backbone.stem.0"
    layer = model.get_submodule(layer_name)
    if not (isinstance(layer, nn.Conv2d) and layer.kernel_size == (4, 4)
            and layer.stride == (4, 4) and layer.in_channels == 3
            and layer.groups == 1 and layer.padding == (0, 0) and layer.bias is not None):
        raise ValueError(f"{layer_name} must be the baseline's biased RGB patch convolution")

    weight = layer.weight.detach().to(device="cpu", dtype=torch.float64)
    bias = layer.bias.detach().to(device="cpu", dtype=torch.float64)
    if condition == "contrast":
        # For y = 0.25*x + 0.375, z_x = 4*z_y + 3*(mean-0.5)/std.
        offset = 3.0 * (weight.new_tensor(MEAN) - 0.5) / weight.new_tensor(STD)
        bias_delta = weight.sum(dim=(-2, -1)) @ offset
    elif condition == "noise":
        binomial = weight.new_tensor([1.0, 2.0, 1.0]) / 4.0
        kernel = torch.outer(binomial, binomial).reshape(1, 1, 3, 3)
        kernels = weight.reshape(-1, 1, 4, 4)
        padded = F.pad(kernels, (1, 1, 1, 1), mode="replicate")
        blurred = F.conv2d(padded, kernel).reshape_as(weight)
        blurred += (weight - blurred).mean(dim=(-2, -1), keepdim=True)
    else:
        raise ValueError(f"Unknown control condition {condition!r}")

    candidates = {}
    for strength in STRENGTHS:
        if condition == "contrast":
            new_weight = (1.0 + 3.0 * strength) * weight
            new_bias = bias + strength * bias_delta
        else:
            new_weight = (1.0 - strength) * weight + strength * blurred
            new_bias = bias
        candidates[f"s{strength}"] = {
            f"{layer_name}.weight": new_weight.float(),
            f"{layer_name}.bias": new_bias.float(),
        }
    return candidates
