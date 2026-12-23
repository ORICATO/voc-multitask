"""Reproducible inference-only candidate processing, independent of image IDs and labels."""
import json

import numpy as np

from evaluation import CACHE, DATA, SPLIT, overlaps, validation_groups
from suppression import select_boxes


def val_ids():
    return json.loads(SPLIT.read_text(encoding="utf-8"))["eval_ids"]


def cached_rows(size, keys=None, split="val", ids=None):
    if ids is None:
        ids = val_ids()
    folder = CACHE / f"{split}_{size}"
    for image_id in ids:
        with np.load(folder / f"{image_id}.npz", allow_pickle=False) as record:
            row = {key: record[key] for key in (record.files if keys is None else keys)}
        row["image_id"] = image_id
        yield row


def pool_at(row, threshold=.05, topk=1000):
    selected = []
    for level in range(5):
        indexes = np.flatnonzero((row["level"] == level) & (row["scores"] > threshold))
        if len(indexes) > topk:
            order = np.argsort(-row["scores"][indexes], kind="stable")[:topk]
            indexes = indexes[order]
        selected.append(indexes)
    keep = np.concatenate(selected)
    return {key: row[key][keep] for key in ("boxes", "labels", "scores", "level")}


def decode(row, iou=.50, threshold=.05, cap=100):
    pool = pool_at(row, threshold)
    keep, _ = select_boxes(pool["boxes"], pool["scores"], pool["labels"], iou, limit=cap)
    return {k: v[keep] for k, v in pool.items()}


def mask_ratio(mask, boxes, labels, samples=7):
    low, high = boxes[:, :2], boxes[:, 2:]
    fractions = (np.arange(samples, dtype=np.float32) + .5) / samples
    grid = low[:, :, None] + (high-low)[:, :, None] * fractions
    xs = np.floor(grid[:, 0]).astype(np.int32).clip(0, mask.shape[1]-1)
    ys = np.floor(grid[:, 1]).astype(np.int32).clip(0, mask.shape[0]-1)
    return (mask[ys[:, :, None], xs[:, None, :]] == labels[:, None, None]).mean((1, 2), dtype=np.float32)


def vote_coordinates(det, pool, threshold, power, fraction):
    """Vote on regressed corners using nearby same-class hypotheses before suppression."""
    boxes = det["boxes"].copy()
    for c in np.unique(det["labels"]):
        targets = det["labels"] == c
        neighbor = pool["labels"] == c
        if neighbor.sum() <= 1:
            continue
        proposals = pool["boxes"][neighbor]
        iou = overlaps(boxes[targets], proposals)
        weight = (iou >= threshold) * (pool["scores"][neighbor] ** power)[None, :]
        denominator = weight.sum(1, keepdims=True)
        votes = (weight @ proposals) / np.maximum(denominator, 1.e-10)
        boxes[targets] += np.where(denominator > 0, (votes-boxes[targets])*fraction, 0)
    return boxes


def class_features(row, det):
    labels = det["labels"] - 1
    scores = det["scores"]
    mask = row["mask"]
    ratio = mask_ratio(mask, det["boxes"], det["labels"])
    area = np.bincount(mask.ravel(), minlength=21)[1:21] / mask.size
    feats = {"image": row["p"], "area": area}
    for key, threshold in (("maximum", 0), ("one", .02), ("s05", .05), ("s10", .10),
                           ("s20", .20), ("s30", .30), ("s50", .50)):
        per_class = np.zeros(20, dtype=np.float32)
        np.maximum.at(per_class, labels, scores * (ratio >= threshold))
        feats[key] = per_class
    for key, scale in (("soft", .25), ("soft10", .10)):
        change = np.zeros(20, dtype=np.float32)
        np.maximum.at(change, labels, scores * (.5+.5*np.sqrt(np.minimum(1, ratio/scale))))
        feats[key] = change
    return feats


def classify(features, config):
    image = features["image"]
    maximum = features["maximum"]
    area = features["area"]
    gate = config.get("gate", "s10")
    threshold = config.get("threshold", .40)
    p = config.get("image", .50)
    present = (image >= p) | (maximum >= config.get("strong", .75)) | (features[gate] >= threshold)
    if config.get("area_gate"):
        present |= (area >= config["area_gate"]) & (maximum >= config.get("area_det", 0))
    if config.get("rescue"):
        present |= (image >= config["rescue"]) & (features["one"] >= config.get("rescue_det", .20))
    if config.get("plant", True):
        present[..., 15] = (image[..., 15] >= .50) | (maximum[..., 15] >= .50)
    return present


def original_joint_scores(row, det):
    support = mask_ratio(row["mask"], det["boxes"], det["labels"])
    return det["scores"] * (.5 + .5 * np.sqrt(np.minimum(1, 4*support)))


def stack_features(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}
