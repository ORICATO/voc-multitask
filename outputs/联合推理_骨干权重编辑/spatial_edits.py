"""Closed-form edits of two ConvNeXt V2 spatial filters, using training labels only."""
import numpy as np
import torch
import torch.nn.functional as F


MAX_IMAGES = 40
SITES = 64
CHANNEL_NORM_LIMIT = 0.025
RIDGE = 0.15
STAGES = {"small_thin": 0, "crowded": 1}


def _pick(mask, limit=SITES):
    coords = np.argwhere(mask)
    if len(coords) > limit:
        coords = coords[np.linspace(0, len(coords)-1, limit, dtype=int)]
    return coords


def _small_region(mask):
    """Prefer rare visible classes, then predominantly narrow class silhouettes."""
    valid = (mask != 255).sum()
    choices = []
    for label in np.unique(mask):
        if label in (0, 255):
            continue
        region = mask == label
        count = int(region.sum())
        share = count / valid
        if count < 2 or share > .25:
            continue
        # A 3x3 feature-cell neighbourhood spans 12 input pixels here.
        full = np.lib.stride_tricks.sliding_window_view(np.pad(region, 1), (3, 3)).all(axis=(-1,-2))
        core_share = float(full.sum()) / count
        if share <= .03 or core_share <= .35:
            choices.append((share, int(label), core_share, region))
    if not choices:
        return None
    share, label, core_share, region = min(choices, key=lambda a: (a[0], a[1]))
    coords = np.argwhere(region)
    center = coords[np.square(coords - coords.mean(0)).sum(1).argmin()]
    # Crop at feature-cell boundaries; compare the central region to avoid crop-edge padding.
    crop = min(64, *mask.shape)
    origin = np.clip(center - crop // 2, 0, np.array(mask.shape)-crop)
    y, x = map(int, origin)
    interior = np.zeros_like(region)
    interior[y+3:y+crop-3, x+3:x+crop-3] = True
    sampled = _pick(region & interior)
    if len(sampled) == 0:
        return None
    return sampled, origin, crop, label, share, core_share


def _crowded_region(mask, boxes, labels):
    """Locate visible target pixels in overlapping different-class boxes and clean references."""
    if len(boxes) < 2:
        return None
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    px, py = (xx+.5)*8, (yy+.5)*8
    rects = [(px>=x0)&(px<x1)&(py>=y0)&(py<y1) for x0,y0,x1,y1 in boxes]
    # Exclude all other-class boxes when gathering unoccluded proxy examples.
    clean = []
    for k, rect in enumerate(rects):
        available = rect & (mask == labels[k])
        for h, other in enumerate(rects):
            if labels[h] != labels[k]:
                available &= ~other
        clean.append(_pick(available))
    best = None
    for k, rect in enumerate(rects):
        if len(clean[k]) < 3:
            continue
        for h, other in enumerate(rects):
            if labels[h] == labels[k] or len(clean[h]) < 3:
                continue
            overlap = rect & other
            if overlap.sum() < .10 * max(1, min(rect.sum(), other.sum())):
                continue
            target = overlap & (mask == labels[k])
            count = int(target.sum())
            if count >= 3 and (best is None or count > best[0]):
                best = (count, _pick(target), clean[k], clean[h], int(labels[k]), int(labels[h]))
    return best


def _at(feature, points):
    points = torch.as_tensor(points, device=feature.device, dtype=torch.long)
    return feature[0, :, points[:,0], points[:,1]]


def _patches(feature, points):
    points = torch.as_tensor(points, device=feature.device, dtype=torch.long)
    offsets = torch.arange(7, device=feature.device)
    y = points[:, 0, None, None] + offsets[None, :, None]
    x = points[:, 1, None, None] + offsets[None, None, :]
    patch = F.pad(feature, (3,3,3,3))[0, :, y, x].flatten(2).float()
    return patch - patch.mean(2, keepdim=True)


def _accumulate(gram, rhs, feature, coords, desired, anchors):
    x = _patches(feature, coords)
    gram.add_(torch.bmm(x.transpose(1,2), x) / len(coords))
    rhs.add_(torch.bmm(x.transpose(1,2), desired.float().unsqueeze(2)) / len(coords))
    if len(anchors):
        fixed = _patches(feature, anchors)
        gram.add_(torch.bmm(fixed.transpose(1,2), fixed) / len(anchors))


@torch.inference_mode()
def build_spatial(model, dataset, ids):
    """Return CPU float32 additive deltas, without modifying the supplied model."""
    ids = list(ids)
    if list(dataset.ids) != ids or len(set(ids)) != len(ids):
        raise ValueError("Training IDs must be unique and aligned with dataset.ids")
    if dataset.train or model.training:
        raise ValueError("Use unaugmented training records (dataset.train=False) and model.eval()")
    bb = model.backbone
    layers = {name: bb.stages[index].blocks[0].conv_dw for name,index in STAGES.items()}
    keys = {name: f"backbone.stages.{index}.blocks.0.conv_dw.weight" for name,index in STAGES.items()}
    normal = {}
    stats = {}
    for name, layer in layers.items():
        c = layer.in_channels
        assert layer.weight.shape == (c,1,7,7) and layer.groups == c
        normal[name] = (layer.weight.new_zeros((c,49,49), dtype=torch.float32),
                        layer.weight.new_zeros((c,49,1), dtype=torch.float32))
        stats[name] = dict(images=[], target_sites=0, anchor_sites=0,
                           layer=keys[name], channel_norm_limit=CHANNEL_NORM_LIMIT, ridge=RIDGE)
    device = layers["small_thin"].weight.device
    for i, expected in enumerate(ids):
        if all(len(v["images"]) >= MAX_IMAGES for v in stats.values()):
            break
        sample = dataset[i]
        if sample["image_id"] != expected:
            raise ValueError("Dataset returned misaligned image")
        mask = sample["mask"].cpu().numpy()
        # Cell centres of the stride-4 and stride-8 stages in letterboxed canvas coordinates.
        m4, m8 = mask[2::4, 2::4], mask[4::8, 4::8]
        small = _small_region(m4) if len(stats["small_thin"]["images"]) < MAX_IMAGES else None
        crowd = (_crowded_region(m8, sample["boxes"].cpu().numpy(), sample["labels"].cpu().numpy())
                 if len(stats["crowded"]["images"]) < MAX_IMAGES else None)
        if small is None and crowd is None:
            continue
        image = sample["image"].unsqueeze(0).to(device=device, dtype=layers["small_thin"].weight.dtype)
        stem = bb.stem(image)
        x4 = bb.stages[0].downsample(stem)
        if small is not None:
            coords, origin, crop, label, share, core_share = small
            y, x = 4*origin
            zoom = F.interpolate(image[:, :, y:y+4*crop, x:x+4*crop], scale_factor=2,
                                 mode="bilinear", align_corners=False)
            conv = layers["small_thin"]
            teacher = F.avg_pool2d(conv(bb.stages[0].downsample(bb.stem(zoom))), 2)
            desired = _at(teacher, coords-origin) - _at(conv(x4), coords)
            anchors = _pick((m4 != 255) & (m4 != label))
            _accumulate(*normal["small_thin"], x4, coords, desired, anchors)
            s = stats["small_thin"]
            s["images"].append(dict(id=str(expected), label=label, area_share=share, core_share=core_share))
            s["target_sites"] += len(coords)
            s["anchor_sites"] += len(anchors)
        if crowd is not None:
            _, coords, own, other, label, competitor = crowd
            stage0 = bb.stages[0].blocks(x4)
            x8 = bb.stages[1].downsample(stage0)
            responses = layers["crowded"](x8)
            target = _at(responses, own).float().mean(1)
            direction = target - _at(responses, other).float().mean(1)
            distance = direction.norm().clamp_min(1e-6)
            direction = direction / distance
            # Move only towards the same-image target prototype on its separation axis.
            gap = (direction[:,None] * (target[:,None] - _at(responses, coords))).sum(0)
            desired = direction[:,None] * gap.clamp(min=0).minimum(distance)[None,:]
            anchors = np.concatenate((own, other))
            _accumulate(*normal["crowded"], x8, coords, desired, anchors)
            s = stats["crowded"]
            s["images"].append(dict(id=str(expected), label=label, competitor=competitor))
            s["target_sites"] += len(coords)
            s["anchor_sites"] += len(anchors)
    patches = {}
    for name, (gram, rhs) in normal.items():
        s = stats[name]
        if not s["target_sites"]:
            raise ValueError(f"No eligible training sites for {name} among {len(ids)} calibration images")
        diag = gram.diagonal(dim1=-2, dim2=-1)
        ridge = RIDGE * diag.mean(1, keepdim=True).clamp_min(1.e-6)
        diag.add_(ridge)
        delta = torch.linalg.solve(gram, rhs).squeeze(2)
        # Zero DC change and per-filter norm cap. The latter also bounds the complete layer.
        delta -= delta.mean(1, keepdim=True)
        weight = layers[name].weight.detach().float().flatten(1)
        limit = CHANNEL_NORM_LIMIT * weight.norm(dim=1, keepdim=True)
        delta *= (limit / delta.norm(dim=1, keepdim=True).clamp_min(1.e-12)).clamp(max=1.)
        if not torch.isfinite(delta).all() or not delta.abs().any():
            raise RuntimeError(f"Degenerate or nonfinite spatial solution for {name}")
        s["image_count"] = len(s["images"])
        s["relative_layer_norm"] = float(delta.norm() / weight.norm())
        s["relative_channel_norm_max"] = float((delta.norm(dim=1) / weight.norm(dim=1).clamp_min(1.e-12)).max())
        patches[name] = {keys[name]: delta.reshape_as(layers[name].weight).cpu().contiguous()}
    build_spatial.stats = stats
    return patches


build_spatial.stats = {}
