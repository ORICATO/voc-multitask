"""Two independent, training-only additive edits for the original ConvNeXt-V2 backbone."""

from collections import defaultdict
from math import sqrt
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import torch
from torch.nn import functional as F


VOC = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog "
       "horse motorbike person pottedplant sheep sofa train tvmonitor").split()
PAIRS = (("chair", "sofa"), ("cat", "dog"), ("cow", "sheep"))
SMALL = 0.05


def _calibration_indices(dataset, ids):
    """Stratify by training labels and box size before any model evaluation."""
    small_ids, all_ids = defaultdict(list), defaultdict(list)
    for i, image_id in enumerate(ids):
        xml = ET.parse(Path(dataset.base) / "trainval_annotations" / (image_id + ".xml"))
        area = int(xml.findtext("size/height")) * int(xml.findtext("size/width"))
        boxes = defaultdict(list)
        for obj in xml.findall("object"):
            box = obj.find("bndbox")
            x1, y1, x2, y2 = (int(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes[obj.findtext("name")].append((x2 - x1 + 1) * (y2 - y1 + 1))
        for j, state in enumerate(dataset.classification[image_id]):
            name = VOC[j]
            if state == 1 and boxes[name]:
                all_ids[name].append(i)
                if max(boxes[name]) < SMALL * area:
                    small_ids[name].append(i)
    rng = random.Random(72617)
    selected = set()
    for name in VOC:
        selected.update(rng.sample(small_ids[name], min(4, len(small_ids[name]))))
    for pair in PAIRS:
        for name in pair:
            selected.update(rng.sample(all_ids[name], min(10, len(all_ids[name]))))
    remaining = sorted(set(range(len(ids))) - selected)
    selected.update(rng.sample(remaining, min(160, len(ids)) - len(selected)))
    totals = {c: {"total": len(all_ids[c]), "small": len(small_ids[c])} for c in VOC}
    return sorted(selected), totals


def _observations(dataset, ids, indices_to_read, model, layer):
    """Pool the input to fc2 in annotated foreground and same-image background."""
    samples = defaultdict(list)
    capture = []
    hook = layer.register_forward_pre_hook(lambda module, args: capture.append(args[0]))
    try:
        for start in range(0, len(indices_to_read), 4):
            selected = indices_to_read[start:start + 4]
            batch = [dataset[i] for i in selected]
            if [s["image_id"] for s in batch] != [ids[i] for i in selected]:
                raise ValueError("Calibration IDs and dataset order differ")
            images = torch.stack([s["image"] for s in batch]).to(layer.weight)
            capture.clear()
            output = model.backbone(images)[-1]
            h, w = output.shape[-2:]
            hidden = capture.pop()
            if hidden.shape != (len(batch), h, w, layer.in_features):
                raise ValueError(f"Unexpected ConvNeXt fc2 input {hidden.shape}")
            for sample, cells in zip(batch, hidden):
                labels = sample["class_labels"]
                indices = torch.where(labels == 1)[0].tolist()
                mask = sample["mask"]
                masks = torch.stack([mask == k for k in [0, *(j + 1 for j in indices)]])
                fractions = F.adaptive_avg_pool2d(masks.float(), (h, w)).flatten(1)
                mass = fractions.sum(1)
                # Void, padding and other foreground classes do not count as background.
                if mass[0] <= 0:
                    continue
                pooled = ((fractions / mass[:, None].clamp_min(1e-9)).to(cells.device)
                          @ cells.reshape(h * w, -1).float()).cpu()
                rh, rw = sample["geometry"].resized_size
                for row, j in enumerate(indices, 1):
                    boxes = sample["boxes"][sample["labels"] == j + 1]
                    if not len(boxes) or mass[row] <= 0:
                        continue
                    areas = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(1)
                    small = float(areas.max()) < SMALL * rh * rw
                    samples[VOC[j]].append((pooled[row], pooled[0], small))
    finally:
        hook.remove()
    return samples


def _mean(rows, index=0):
    return torch.stack([r[index] for r in rows]).mean(0)


def _add_contrast(delta, weight, direction, positive, negative, anchors, gain):
    """Normalize a sparse linear gate by its measured foreground contrast."""
    difference = positive - negative
    # Favor channels with consistent separation relative to their usual magnitude.
    scale = torch.stack([positive.abs(), negative.abs(), *(a.abs() for a in anchors)]).mean(0)
    indices = (difference.abs() / scale.clamp_min(scale.mean() * 0.1 + 1e-8)).topk(32).indices
    controls = torch.stack(anchors)[:, indices].double()
    local = difference[indices].double()
    # A background/centroid anchor has zero response to this gate at calibration.
    gate = local - torch.linalg.pinv(controls, rtol=1e-6) @ (controls @ local)
    response = local @ gate
    if response <= 1e-8:
        return None
    gate = (gate / response).float()
    update = torch.outer(direction, gate) * gain
    ceiling = 0.50 * weight[:, indices].norm()
    scale_factor = min(1.0, float(ceiling / update.norm().clamp_min(1e-10)))
    delta[:, indices] += update * scale_factor
    return {"channels": indices.tolist(), "target_logit_contrast": gain,
            "component_scale": scale_factor, "component_norm": float(update.norm()) * scale_factor}


@torch.no_grad()
def build_semantic(model, dataset, ids):
    """Return independent delta dictionaries for the model supplied by the caller."""
    ids = list(ids)
    if not ids or len(ids) != len(dataset) or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty set of unique, aligned calibration IDs")
    if model.training or getattr(dataset, "train", False):
        raise ValueError("Use eval-mode weights and deterministic views of the training images")
    key = "backbone.stages.3.blocks.2.mlp.fc2.weight"
    block = model.backbone.stages[3].blocks[-1]
    layer = block.mlp.fc2
    if dict(model.named_parameters()).get(key) is not layer.weight:
        raise ValueError("Unexpected backbone architecture")
    selected, totals = _calibration_indices(dataset, ids)
    observations = _observations(dataset, ids, selected, model, layer)
    weight = layer.weight.detach().float().cpu()
    scores = model.heads.classification.classifier.weight.detach().float().cpu()
    gamma = getattr(block, "gamma", None)
    if gamma is not None:
        scores = scores * gamma.detach().float().cpu().reshape(1, -1)
    # Minimal output-space direction for a unit change in each specified class
    # logit, subject to zero change in the other frozen linear classifier rows.
    dual = torch.linalg.pinv(scores.double()).float()
    edits = {name: {key: torch.zeros_like(weight)} for name in ("confusion", "coverage")}
    stats = {name: {"components": {}} for name in edits}
    stats["candidate_training_images"] = len(ids)
    stats["training_box_scale_counts"] = totals
    stats["calibration_images"] = len(selected)
    stats["calibration_ids"] = [ids[i] for i in selected]
    stats["eligible_class_images"] = {
        c: {"total": len(observations[c]), "small": sum(r[2] for r in observations[c])}
        for c in VOC
    }
    stats["small_max_box_fraction"] = SMALL
    stats["calibration_policy"] = "real training images, no synthetic views or new labels"

    for a, b in PAIRS:
        left, right = observations[a], observations[b]
        if min(len(left), len(right)) < 2:
            continue
        positive, negative = _mean(left), _mean(right)
        background = (_mean(left, 1) + _mean(right, 1)) / 2
        direction = (dual[:, VOC.index(a)] - dual[:, VOC.index(b)]) / 2
        component = _add_contrast(edits["confusion"][key], weight, direction,
                                  positive, negative, [(positive + negative) / 2, background], 2.0)
        if component:
            stats["confusion"]["components"][f"{a}/{b}"] = component

    for index, name in enumerate(VOC):
        rows = observations[name]
        small = [r for r in rows if r[2]]
        large = [r for r in rows if not r[2]]
        if len(small) < 2:
            continue
        positive, negative = _mean(small), _mean(small, 1)
        # Reweight underrepresented real small targets. Preserve the observed
        # average response on larger objects of the same class, when available.
        anchors = [negative]
        if len(large) >= 2:
            anchors.append(_mean(large))
        gain = min(3.0, sqrt(totals[name]["total"] / max(1, totals[name]["small"])))
        component = _add_contrast(edits["coverage"][key], weight, dual[:, index],
                                  positive, negative, anchors, gain)
        if component:
            stats["coverage"]["components"][name] = component

    for name, tensors in edits.items():
        delta = tensors[key]
        norm = float(delta.norm())
        if not norm or not torch.isfinite(delta).all():
            raise ValueError(f"No usable {name} edit from these calibration samples")
        # A final budget caps the joint effect of overlapping rank-one updates.
        budget = 0.03 * float(weight.norm())
        factor = min(1.0, budget / norm)
        delta.mul_(factor)
        stats[name].update(weight=key, total_scale=factor, norm=norm * factor,
                           relative_norm=norm * factor / float(weight.norm()))
    build_semantic.stats = stats
    return edits
