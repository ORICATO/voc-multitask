"""Closed-form additive edits to the original 4x4 ConvNeXt stem, fit on training IDs."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter


MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
IMAGING = {"clean": 4, "blur": 3, "noise": 3, "dark": 1, "contrast": 1}
PROTECT = {"edge": 2, "interior": 2, "context": 1}


class PatchFit:
    """Accumulate affine ridge moments, balancing groups by explicit weights."""
    def __init__(self, weights):
        self.weights = weights
        self.gram = {k: np.zeros((49, 49)) for k in weights}
        self.cross = {k: np.zeros((49, 48)) for k in weights}
        self.count = dict.fromkeys(weights, 0)

    def add(self, name, observed, residual=None):
        if len(observed) == 0:
            return
        x = np.ones((len(observed), 49))
        x[:, :48] = observed
        self.gram[name] += x.T @ x
        if residual is not None:
            self.cross[name] += x.T @ residual.astype(np.float64)
        self.count[name] += len(x)

    def fold(self, stem, name, cap):
        present = [k for k,n in self.count.items() if n]
        factors = {k: self.weights[k] / self.count[k] for k in present}
        gram = sum(factors[k] * self.gram[k] for k in present)
        cross = sum(factors[k] * self.cross[k] for k in present)
        mean = gram[-1, :48] / gram[-1, -1]
        variance = np.maximum(gram.diagonal()[:48] - gram[-1, -1] * mean**2, 0)
        ridge = .01 * max(variance.mean(), 1e-10)
        gram[np.arange(48), np.arange(48)] += ridge
        affine = np.linalg.solve(gram, cross)
        weight = stem.weight.detach().cpu().double().numpy()
        bias = stem.bias.detach().cpu().double().numpy()
        # A row patch x maps to x + xD + a; folding produces W D.T and W a.
        flat = weight.reshape(-1, 48)
        dw = (flat @ affine[:48].T).reshape(weight.shape)
        db = flat @ affine[-1]
        rel = np.hypot(np.linalg.norm(dw), np.linalg.norm(db)) / np.hypot(
            np.linalg.norm(weight), np.linalg.norm(bias))
        if not np.isfinite(rel):
            raise ValueError("Nonfinite stem correction")
        scale = min(1., cap / max(rel, 1e-30))
        patch = {name + ".weight": torch.from_numpy((dw*scale).astype("float32")),
                 name + ".bias": torch.from_numpy((db*scale).astype("float32"))}
        stats = dict(patch_counts=self.count, group_weights=self.weights, ridge_fraction=.01,
                     raw_relative_norm=float(rel), applied_scale=float(scale),
                     relative_stem_norm=float(rel*scale), cap=cap)
        return patch, stats


def _rgb8(values):
    return Image.fromarray(np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8))


def _patches(image, y, x, top, left):
    # Coordinates select aligned stem patches entirely inside the resized content.
    iy = y[:, None, None] - top + np.arange(4)[None, :, None]
    ix = x[:, None, None] - left + np.arange(4)[None, None, :]
    blocks = (image[iy, ix].astype(np.float32) / 255 - MEAN) / STD
    return blocks.transpose(0, 3, 1, 2).reshape(len(x), 48)


def _agreement(sample, yy, xx):
    mask = np.asarray(sample["mask"])
    labels = np.asarray(sample["class_labels"])
    cy, cx = yy + 2, xx + 2
    classes = mask[cy, cx]
    joint = np.zeros(classes.shape, bool)
    for box, cls in zip(np.asarray(sample["boxes"]), np.asarray(sample["labels"])):
        if labels[cls-1] == 1:
            x0, y0, x1, y1 = box
            joint |= (classes == cls) & (cx+.5 >= x0) & (cx+.5 < x1) & (cy+.5 >= y0) & (cy+.5 < y1)
    # To qualify as an edge, another *valid* class must occur within eight pixels.
    edge = np.zeros(classes.shape, bool)
    for dy, dx in ((0,-8),(0,8),(-8,0),(8,0),(-6,-6),(-6,6),(6,-6),(6,6)):
        other = mask[(cy+dy).clip(0, mask.shape[0]-1), (cx+dx).clip(0, mask.shape[1]-1)]
        edge |= (other != 255) & (other != classes)
    return joint & edge, joint & ~edge, (classes != 255) & ~joint


@torch.inference_mode()
def build_robust(model, dataset, ids):
    """Return candidate -> additive backbone.* deltas. Calibration uses CPU only."""
    build_robust.stats = {}
    name, stem = next(((n,m) for n,m in model.named_modules()
                       if n.startswith("backbone.stem.") and isinstance(m, torch.nn.Conv2d)), (None,None))
    if (stem is None or stem.kernel_size != (4,4) or stem.stride != (4,4) or
        stem.in_channels != 3 or stem.groups != 1 or stem.bias is None or
        stem.padding != (0,0) or stem.dilation != (1,1)):
        raise ValueError("Expected the original unpadded RGB stride-4 stem with bias")
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Provide unique, nonempty training calibration IDs")
    supplied_count = len(ids)
    ids = sorted(ids, key=lambda x: hashlib.sha256(("robust-cal/" + x).encode()).digest())[:64]
    lookup = {value:i for i,value in enumerate(dataset.ids)}
    imaging, protect = PatchFit(IMAGING), PatchFit(PROTECT)
    for iid in ids:
        sample = dataset[lookup[iid]]
        geom = sample["geometry"]
        h,w = geom.resized_size
        left,top = geom.pad_xy
        rows = np.arange((top+3)//4, (top+h)//4)*4
        cols = np.arange((left+3)//4, (left+w)//4)*4
        yy,xx = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))
        if not len(xx):
            continue
        seed = int.from_bytes(hashlib.sha256(("robust-stem/" + iid).encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        uniform = rng.choice(len(xx), min(len(xx), 512), replace=False)
        with Image.open(Path(dataset.base)/"trainval_images"/(iid+".jpg")) as file:
            rgb = file.convert("RGB")
        def resized(im):
            arr = np.asarray(im.resize((w,h), Image.Resampling.BILINEAR))
            return arr[:, ::-1] if geom.flipped else arr
        clean = resized(rgb)
        blurred = resized(rgb.filter(ImageFilter.GaussianBlur(radius=2)))
        values = np.asarray(rgb, dtype=np.float32)/255
        noise = rng.standard_normal(values.shape, dtype=np.float32) * .12
        observed = {"blur": blurred, "noise": resized(_rgb8(values+noise)),
                    "dark": resized(_rgb8(.5*values)), "contrast": resized(_rgb8(.5+.25*(values-.5)))}
        def patches(array, selected):
            return _patches(array, yy[selected], xx[selected], top, left)
        reference = patches(clean, uniform)
        imaging.add("clean", reference)
        for group, array in observed.items():
            x = patches(array, uniform)
            imaging.add(group, x, reference-x)
        for group, valid in zip(PROTECT, _agreement(sample, yy, xx)):
            indices = np.flatnonzero(valid)
            selected = rng.choice(indices, min(len(indices), 192), replace=False)
            x = patches(clean, selected)
            # Only agreed semantic edges request a mild unsharp residual. Interior and
            # other labelled regions explicitly request untouched original activations.
            residual = .20*(x-patches(blurred, selected)) if group == "edge" else None
            protect.add(group, x, residual)
    if not imaging.count["clean"]:
        raise ValueError("Training calibration produced no valid patches")
    result = {}
    stats = dict(calibration_ids=ids, supplied_training_ids=supplied_count, max_calibration_images=64,
                 sampling="lowest SHA256(robust-cal/ + training_image_id)", candidates={}, seed_prefix="robust-stem/",
                 distortions={"blur":"native RGB Gaussian radius 2", "noise":"native RGB iid Gaussian sigma .12",
                              "dark":"RGB times .5", "contrast":"RGB centered at .5, slope .25"})
    result["imaging"], stats["candidates"]["imaging"] = imaging.fold(stem, name, .035)
    if protect.count["edge"] and protect.count["interior"]:
        result["task_preserve"], stats["candidates"]["task_preserve"] = protect.fold(stem, name, .02)
        stats["candidates"]["task_preserve"]["edge_target"] = "clean + .20*(clean-blur), zero residual elsewhere"
    else:
        stats["task_preserve_skipped"] = {"reason":"no supported edges or interiors", "counts":protect.count}
    build_robust.stats = stats
    return result


build_robust.stats = {}
