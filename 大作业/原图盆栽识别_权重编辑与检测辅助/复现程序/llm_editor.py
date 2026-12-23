"""Generate four sparse, input-dependent ConvNeXtV2 fc2 edits.

The fixed budget is two region readouts times two strengths, with at most eight
existing hidden channels per candidate. Each readout is computed once from the
provided training summaries. A rank-one update then couples its scalar response
to one output direction. Only the replacement weight is returned.
"""

import torch


_BLOCK = {"C5": (3, 2, 1024), "C4": (2, 26, 512)}


def _read(stats, name, width):
    value = torch.as_tensor(stats[name]).detach().to(device="cpu", dtype=torch.float64)
    if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] != width:
        raise ValueError(f"{name} must be a nonempty matrix with {width} columns")
    if not torch.isfinite(value).all():
        raise ValueError(f"nonfinite values in {name}")
    return value


def _classification_rows(model, width):
    heads = [(name, layer) for name, layer in model.named_modules()
             if isinstance(layer, torch.nn.Linear)
             and layer.in_features == width and layer.out_features == 20]
    if len(heads) > 1:
        heads = [(name, layer) for name, layer in heads
                 if any(word in name.lower() for word in ("class", "cls"))]
    if len(heads) != 1:
        raise ValueError("Cannot uniquely identify the 20-class classification readout")
    return heads[0][1].weight.detach().cpu().double()


def _activation_gate(pos, bg, neg, context):
    # Each group's total influence is independent of its sample count. The
    # signed score favors channels whose mean contrast is stable within groups.
    region = pos - bg
    mean_contrast = region.mean(0) + (0.25 + context) * (bg.mean(0) - neg.mean(0))
    spread = (region.var(0, unbiased=False) + bg.var(0, unbiased=False)
              + neg.var(0, unbiased=False))
    energy = (pos.square().mean(0) + bg.square().mean(0) + neg.square().mean(0)) / 3
    floor = energy.mean().clamp_min(1e-16) * 1e-4
    score = mean_contrast.abs() / (spread + 0.1 * energy + floor).sqrt()
    indices = score.argsort(descending=True, stable=True)[:8]

    scale = (energy[indices] + floor).sqrt()
    support = (pos[:, indices] / scale, bg[:, indices] / scale, neg[:, indices] / scale)
    targets = (1.0, context, -0.12)
    group_weights = (1.0, 1.0, 2.0)
    # Direct solution of an eight-dimensional moment system. No intercept is
    # available in a column edit, so the readout uses raw activation levels.
    gram = 0.10 * torch.eye(len(indices), dtype=pos.dtype)
    rhs = torch.zeros(len(indices), dtype=pos.dtype)
    for features, target, weight in zip(support, targets, group_weights):
        gram += (weight / len(features)) * (features.T @ features)
        rhs += weight * target * features.mean(0)
    return indices, torch.linalg.solve(gram, rhs) / scale


@torch.no_grad()
def propose(model, stage, stats):
    """Return candidate name -> {state_dict key -> full CPU float32 tensor}."""
    stage_id, block_id, width = _BLOCK[stage]
    prefix = f"backbone.stages.{stage_id}.blocks.{block_id}."
    key = prefix + "mlp.fc2.weight"
    state = model.state_dict()
    original = state[key].detach().to(device="cpu", dtype=torch.float32)
    if original.shape != (width, 4 * width):
        raise ValueError(f"Unexpected weight shape for {key}: {original.shape}")
    pos, bg, neg = (_read(stats, name, 4 * width) for name in ("pos", "bg", "neg"))
    out_pos, out_bg, out_neg = (_read(stats, "out_" + name, width)
                                for name in ("pos", "bg", "neg"))
    if pos.shape != bg.shape or out_pos.shape != out_bg.shape:
        raise ValueError("Positive foreground and background rows must be paired")
    if len(pos) != len(out_pos) or len(neg) != len(out_neg):
        raise ValueError("Hidden and output rows must refer to the same groups")

    # A rare zero layer-scale coefficient makes the corresponding output row
    # unreachable. Work in the reachable output space before taking projections.
    gamma = state.get(prefix + "gamma")
    gamma = (torch.ones(width, dtype=torch.float64) if gamma is None
             else gamma.detach().cpu().double().reshape(width))
    reachable = gamma.abs() > 1e-8
    contrast = out_pos - out_bg
    if stage == "C5":
        rows = _classification_rows(model, width) * reachable
        others = torch.cat((rows[:15], rows[16:]))
        direction = rows[15] - (rows[15] @ torch.linalg.pinv(others)) @ others
    else:
        # Preserve feature units while discounting contrasts with large
        # between-image variance relative to their mean.
        contrast_mean = contrast.mean(0)
        spread = contrast.var(0, unbiased=False)
        reliability = contrast_mean.abs() / (contrast_mean.square() + spread + 1e-12).sqrt()
        direction = (contrast_mean + 0.25 * (out_pos.mean(0) - out_neg.mean(0)))
        direction = direction * (0.25 + 0.75 * reliability) * reachable
    if direction.norm() <= 1e-10:
        raise ValueError("No supported edit direction in this stage")
    direction = direction / direction.norm()
    natural_scale = contrast.norm(dim=1).median()
    if natural_scale <= 1e-10:
        raise ValueError("Foreground and background give zero typical contrast")
    output = torch.zeros_like(direction)
    output[reachable] = natural_scale * direction[reachable] / gamma[reachable]

    candidates = {}
    for name, context in (("region", 0.0), ("region_context", 0.20)):
        indices, gate = _activation_gate(pos, bg, neg, context)
        for strength_name, strength in (("moderate", 0.60), ("strong", 1.50)):
            updated = original.clone()
            delta = strength * torch.outer(output, gate)
            updated[:, indices] = (original[:, indices].double() + delta).float()
            if not torch.isfinite(updated[:, indices]).all():
                raise ValueError("Candidate exceeds float32 range")
            candidates[f"{name}_{strength_name}"] = {key: updated}
    return candidates
