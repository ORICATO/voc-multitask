"""Paired VOC inference on original, low-contrast, and Gaussian-noise inputs."""
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image


CONDITIONS = ("clean", "contrast", "noise")


def setup(code, weights, data, device):
    """Load an exported baseline checkpoint and reproduce its train/val split."""
    code = Path(code).resolve()
    sys.path[:0] = [str(code), str(code / "vendor")]

    import torch
    from backbone import build_backbone
    from data import split_ids
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = dict(checkpoint["args"])
    train_ids, val_ids = split_ids(data, cfg["seed"], cfg["train_ratio"])
    if len(set(train_ids + val_ids)) != len(train_ids) + len(val_ids):
        raise ValueError("Duplicate IDs found in the baseline split")
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    return model.to(device).eval(), cfg, train_ids, val_ids


def _corrupt(image, image_id, condition):
    """Operate on decoded RGB at native resolution, then round to the baseline's RGB8 format."""
    if condition == "clean":
        return image
    values = np.asarray(image, dtype=np.float32) / 255.0
    if condition == "contrast":
        values = 0.5 + 0.25 * (values - 0.5)
    elif condition == "noise":
        digest = hashlib.sha256(("wsp42/" + image_id).encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], byteorder="little")
        rng = np.random.Generator(np.random.PCG64(seed))
        values = values + rng.standard_normal(values.shape, dtype=np.float32) * 0.12
    else:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
    return Image.fromarray(np.rint(255.0 * np.clip(values, 0.0, 1.0)).astype(np.uint8))


def _open_rgb(data, image_id):
    path = Path(data) / "trainval" / "trainval_images" / f"{image_id}.jpg"
    with Image.open(path) as handle:
        return handle.convert("RGB")


def _to_tensor(image, geometry):
    """Match data.VOCMultiTask(train=False), including padding before normalization."""
    import torch
    from data import MEAN, STD

    rh, rw = geometry.resized_size
    left, top = geometry.pad_xy
    pixels = np.asarray(image.resize((rw, rh), Image.BILINEAR), dtype=np.float32)
    canvas = np.zeros((*geometry.canvas_size, 3), dtype=np.float32)
    canvas[top:top + rh, left:left + rw] = pixels / 255.0
    canvas = (canvas - MEAN) / STD
    return torch.from_numpy(canvas.transpose(2, 0, 1)).contiguous()


def _check_inputs(ids, condition, batch):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
    if batch < 1:
        raise ValueError("batch must be a positive integer")
    if not ids:
        raise ValueError("Expected at least one image ID")


def iter_pairs(cfg, data, ids, condition, batch=4, device="cuda"):
    """Yield clean and paired tensors plus geometry, without reading task annotations."""
    import torch
    from voc_heads import ImageGeometry

    ids = list(ids)
    _check_inputs(ids, condition, batch)
    size = cfg["canvas"]
    for start in range(0, len(ids), batch):
        clean, corrupted, geometry = [], [], []
        for image_id in ids[start:start + batch]:
            image = _open_rgb(data, image_id)
            g = ImageGeometry.letterbox((image.height, image.width), (size, size))
            clean.append(_to_tensor(image, g))
            if condition != "clean":
                corrupted.append(_to_tensor(_corrupt(image, image_id, condition), g))
            geometry.append(g)
        originals = torch.stack(clean).to(device)
        paired = torch.stack(corrupted).to(device) if corrupted else originals
        yield originals, paired, geometry


def evaluate(model, cfg, data, ids, condition, batch=4, device="cuda"):
    """Return baseline macro F1, all-point mAP50, and mIoU on one paired input condition."""
    import torch
    from data import VOCMultiTask, collate
    from metrics import confusion_matrix, detection_map, macro_f1
    from voc_heads import VOC_CLASSES

    ids = list(ids)
    _check_inputs(ids, condition, batch)
    dataset = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"], with_original=True)
    probabilities, class_labels, predictions, truths = [], [], [], []
    matrix = np.zeros((21, 21), dtype=np.int64)
    cls_threshold = cfg["class_threshold"]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ids), batch):
            samples = [dataset[i] for i in range(start, min(start + batch, len(ids)))]
            if condition != "clean":
                for sample in samples:
                    image_id = sample["image_id"]
                    rgb = _corrupt(_open_rgb(data, image_id), image_id, condition)
                    sample["image"] = _to_tensor(rgb, sample["geometry"])
            images, _, geometry, _ = collate(samples)
            outputs = model(images.to(device), geometry)
            results = model.heads.predict(outputs, geometry, class_threshold=cls_threshold,
                                         score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
            if len(results) != len(samples):
                raise RuntimeError("Model returned the wrong number of predictions")
            for prediction, sample in zip(results, samples):
                probabilities.append(prediction["class_probabilities"].float().cpu().numpy())
                class_labels.append(sample["class_labels"].numpy())
                predictions.append({
                    "boxes": prediction["boxes"].float().cpu().numpy(),
                    "scores": prediction["scores"].float().cpu().numpy(),
                    "labels": prediction["labels"].cpu().numpy(),
                })
                truths.append({key: sample["original_" + key].numpy() for key in ("boxes", "labels")})
                matrix += confusion_matrix([prediction["mask"].cpu().numpy()], [sample["original_mask"].numpy()])

    f1 = macro_f1(np.stack(probabilities), np.stack(class_labels), threshold=cls_threshold)
    map50, aps = detection_map(predictions, truths)
    intersections = matrix.diagonal()
    unions = matrix.sum(0) + matrix.sum(1) - intersections
    names = ("background",) + tuple(VOC_CLASSES)
    ious = {name: float(intersections[i] / unions[i]) for i, name in enumerate(names) if unions[i] > 0}
    if not ious:
        raise ValueError("All segmentation pixels are void")
    return {"f1": f1, "mAP50": map50, "mIoU": float(np.mean(list(ious.values()))),
            "n": len(ids), "per_class_ap": dict(zip(VOC_CLASSES, aps)), "per_class_iou": ious}
