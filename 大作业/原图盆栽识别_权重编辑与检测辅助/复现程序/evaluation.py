"""Clean VOC evaluation and image-level pottedplant decision rules."""

import numpy as np


# The public VOC order is zero-based for classification, one-based for FCOS.
PLANT_INDEX = 15
FCOS_THRESHOLDS = (0.35, 0.50, 0.70, 0.85)


def apply_rule(row, *, threshold=0.5, detection=None):
    """Return one image's plant decision while keeping both original scores intact."""
    if not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be in [0, 1]")
    if detection is not None and not 0 < detection <= 1:
        raise ValueError("Detection threshold must be in (0, 1]")
    # Match the FP32 comparisons in the baseline heads, including threshold ties.
    present = np.float32(row["prob"]) >= np.float32(threshold)
    if not present and detection is not None:
        present = np.float32(row["det"]) >= np.float32(detection)
    return bool(present)


def metrics(rows, *, threshold=0.5, detection=None, other_threshold=0.5):
    """Score only valid raw VOC labels. decisions includes every input image in order."""
    if not 0 <= other_threshold <= 1:
        raise ValueError("Classification threshold must be in [0, 1]")
    if not rows:
        raise ValueError("Metrics require at least one image")
    labels = np.asarray([r["labels"] for r in rows])
    probs = np.asarray([r["probs"] for r in rows], dtype=np.float32)
    if labels.shape != (len(rows), 20) or probs.shape != labels.shape:
        raise ValueError("Expected 20 labels and probabilities per image")
    if not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError("Expected raw VOC labels -1, 0, 1")
    guess = probs >= np.float32(other_threshold)
    guess[:, PLANT_INDEX] = [apply_rule(r, threshold=threshold, detection=detection) for r in rows]
    positive = labels == 1
    absent = labels == -1
    tp = np.sum(positive & guess, axis=0)
    fp = np.sum(absent & guess, axis=0)
    fn = np.sum(positive & ~guess, axis=0)
    denominator = 2 * tp + fp + fn
    per_f1 = 2 * tp / np.maximum(denominator, 1)

    p = PLANT_INDEX
    small = positive[:, p] & np.asarray([r["small"] for r in rows], dtype=bool)
    small_n = int(small.sum())
    small_tp = int((small & guess[:, p]).sum())
    return {
        "n": len(rows), "ignored": int((labels[:, p] == 0).sum()),
        "tp": int(tp[p]), "fp": int(fp[p]), "fn": int(fn[p]),
        "tn": int((absent[:, p] & ~guess[:, p]).sum()),
        "precision": float(tp[p] / max(1, tp[p] + fp[p])),
        "recall": float(tp[p] / max(1, tp[p] + fn[p])),
        "f1": float(per_f1[p]), "macro_f1": float(per_f1.mean()),
        "small_n": small_n, "small_tp": small_tp, "small_fn": small_n - small_tp,
        "small_recall": small_tp / small_n if small_n else None,
        "decisions": guess[:, p].tolist(),
    }


def _largest_plant_fraction(truth, original_size):
    boxes = truth["boxes"][truth["labels"] == PLANT_INDEX + 1]
    if len(boxes) == 0:
        return None
    # These are clipped continuous edges of integer VOC annotations. Undo only
    # the rounding error introduced by letterboxing and mapping back to RGB.
    edges = np.rint(boxes).astype(np.int64)
    areas = (edges[:, 2] - edges[:, 0]) * (edges[:, 3] - edges[:, 1])
    h, w = original_size
    return int(areas.max()) / (h * w)


def evaluate(model, cfg, data, ids, device, batch=8):
    """Run all three baseline heads in FP32, returning ordered image rows and totals."""
    import torch
    from torch.utils.data import DataLoader
    from data import VOCMultiTask, collate
    from metrics import confusion_matrix, detection_map, macro_f1
    from voc_heads import VOC_CLASSES

    ids = list(ids)
    if not ids or len(ids) != len(set(ids)) or batch < 1:
        raise ValueError("Expected nonempty, unique image IDs and a positive batch size")
    if VOC_CLASSES[PLANT_INDEX] != "pottedplant":
        raise ValueError("Unexpected VOC class order")
    ds = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"], with_original=True)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=collate)
    rows, predictions, truths = [], [], []
    matrix = np.zeros((21, 21), dtype=np.int64)
    cls_threshold = float(cfg["class_threshold"])
    model.float().eval()
    with torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
        for images, _, geometry, samples in loader:
            outputs = model(images.to(device=device, dtype=torch.float32), geometry)
            items = model.heads.predict(outputs, geometry, class_threshold=cls_threshold,
                                       score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
            if len(items) != len(samples):
                raise RuntimeError("The number of predictions must equal the batch size")
            for item, sample in zip(items, samples):
                probs = item["class_probabilities"].float().cpu().tolist()
                labels = sample["class_labels"].tolist()
                pred = {key: item[key].cpu().numpy() for key in ("boxes", "labels", "scores")}
                truth = {key: sample["original_" + key].numpy() for key in ("boxes", "labels")}
                predictions.append(pred)
                truths.append(truth)
                matrix += confusion_matrix([item["mask"].cpu().numpy()], [sample["original_mask"].numpy()])
                plant_scores = pred["scores"][pred["labels"] == PLANT_INDEX + 1]
                max_area = _largest_plant_fraction(truth, sample["original_size"])
                rows.append({
                    "id": sample["image_id"], "label": labels[PLANT_INDEX],
                    "small": labels[PLANT_INDEX] == 1 and max_area is not None and max_area < 0.05,
                    "max_gt_area_fraction": max_area,
                    "probs": probs, "labels": labels, "prob": probs[PLANT_INDEX],
                    "det": float(plant_scores.max()) if len(plant_scores) else 0.0,
                })
    if [r["id"] for r in rows] != ids:
        raise RuntimeError("Evaluation did not preserve the requested image IDs")
    f1 = macro_f1(np.asarray([r["probs"] for r in rows], dtype=np.float32),
                  np.asarray([r["labels"] for r in rows]), threshold=cls_threshold)
    map50, aps = detection_map(predictions, truths)
    intersections = matrix.diagonal()
    unions = matrix.sum(0) + matrix.sum(1) - intersections
    names = ("background",) + tuple(VOC_CLASSES)
    ious = {name: float(intersections[i] / unions[i]) for i, name in enumerate(names) if unions[i]}
    if not ious:
        raise ValueError("All segmentation pixels are void")
    miou = float(np.mean(list(ious.values())))
    return rows, {
        "n": len(rows), "f1": f1, "mAP50": map50, "mIoU": miou, "mean": (f1 + map50 + miou) / 3,
        "per_class_ap": dict(zip(VOC_CLASSES, aps)), "per_class_iou": ious,
    }
