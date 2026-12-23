"""Validation on original VOC images for the shared three-head baseline."""

import numpy as np
import torch

from voc_heads.geometry import VOC_CLASSES


_CLASS_THRESHOLD = 0.5
_AP_THRESHOLD = 0.01
_COUNT_THRESHOLD = 0.30
_NMS_IOU = 0.5
_NUM_CLASSES = len(VOC_CLASSES)
_NUM_MASK_CLASSES = _NUM_CLASSES + 1


def quantize_voc_boxes(boxes, original_size):
    """Convert continuous original XYXY edges to integer XML boxes and a validity mask.

    Lower edges round down, upper edges round up. The course checker requires
    strictly ordered endpoints even though the integer coordinates are inclusive.
    """
    height, width = original_size
    boxes = np.asarray(boxes).reshape(-1, 4)
    if not np.isfinite(boxes).all():
        raise ValueError("Nonfinite prediction coordinates")
    quantized = np.column_stack((np.floor(boxes[:, :2]) + 1, np.ceil(boxes[:, 2:])))
    np.clip(quantized, 1, (width, height, width, height), out=quantized)
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    valid &= (quantized[:, 2:] > quantized[:, :2]).all(axis=1)
    return quantized.astype(np.int64), valid


def _match_boxes(boxes, gt_boxes):
    """Match score-ordered inclusive VOC boxes to distinct truths of one image/class."""
    matches = np.full(len(boxes), -1, dtype=np.int64)
    if not len(boxes) or not len(gt_boxes):
        return matches
    low = np.maximum(boxes[:, None, :2], gt_boxes[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], gt_boxes[None, :, 2:])
    intersection = np.maximum(high - low + 1, 0).prod(axis=2)
    pred_area = (boxes[:, 2:] - boxes[:, :2] + 1).prod(axis=1)
    gt_area = (gt_boxes[:, 2:] - gt_boxes[:, :2] + 1).prod(axis=1)
    iou = intersection / (pred_area[:, None] + gt_area[None, :] - intersection)
    for row_index, row in enumerate(iou):
        best = row.argmax()
        if row[best] >= 0.5:
            matches[row_index] = best
            iou[row_index + 1:, best] = -1
    return matches


def _add_detections(prediction, target, original_size, detections, gt_counts):
    gt_boxes = target["original_boxes"].cpu().numpy().astype(np.int64)
    gt_labels = target["original_labels"].cpu().numpy()
    # Original targets are exact XML pixel edges; only the origin needs converting.
    gt_boxes[:, :2] += 1
    gt_counts += np.bincount(gt_labels, minlength=_NUM_CLASSES + 1)[1:]
    # Copy the small detection table together instead of synchronizing each column.
    packed = torch.cat((prediction["boxes"].float(), prediction["scores"][:, None].float(),
                        prediction["labels"][:, None].float()), dim=1).cpu().numpy()
    boxes, valid = quantize_voc_boxes(packed[:, :4], original_size)
    order = np.argsort(-packed[valid, 4], kind="stable")
    boxes = boxes[valid][order]
    packed = packed[valid][order]
    for label in np.unique(packed[:, 5]).astype(int):
        selected = packed[:, 5] == label
        indices = _match_boxes(boxes[selected], gt_boxes[gt_labels == label])
        detections[label - 1].extend(zip(packed[selected, 4], indices >= 0))


def _detection_metrics(records, gt_count):
    ordered = sorted(records, key=lambda row: -row[0])
    scores = np.asarray([row[0] for row in ordered])
    hits = np.asarray([row[1] for row in ordered], dtype=bool)
    ap = 0.0
    if hits.size and gt_count:
        precision = hits.cumsum() / np.arange(1, len(hits) + 1)
        # Recall increases by exactly 1 / gt_count at every true-positive rank.
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        ap = float(envelope[hits].sum() / gt_count)
    counted = scores >= _COUNT_THRESHOLD
    tp = int(hits[counted].sum())
    fp = int(counted.sum()) - tp
    fn = int(gt_count) - tp
    return {"gt": int(gt_count), "tp": tp, "fp": fp, "fn": fn,
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, gt_count),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn), "ap50": ap}


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def _summarize(class_counts, detections, gt_counts, confusion, image_count):
    classification, detection, segmentation = {}, {}, {}
    for index, name in enumerate(VOC_CLASSES):
        tp, fp, tn, fn = map(int, class_counts[:, index])
        classification[name] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "sensitivity": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp), "precision": _ratio(tp, tp + fp),
            "accuracy": _ratio(tp + tn, tp + tn + fp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }
        detection[name] = _detection_metrics(detections[index], gt_counts[index])
    for index, name in enumerate(("background", *VOC_CLASSES)):
        tp = int(confusion[index, index])
        gt = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        fp, fn = predicted - tp, gt - tp
        union = tp + fp + fn
        segmentation[name] = {
            "gt_pixels": gt, "tp": tp, "fp": fp, "fn": fn, "precision": _ratio(tp, predicted),
            "recall": _ratio(tp, gt), "dice": _ratio(2 * tp, gt + predicted),
            "iou": _ratio(tp, union) if union else None,
        }
    valid_ious = [v["iou"] for v in segmentation.values() if v["iou"] is not None]
    return {
        "macro_f1": sum(row["f1"] for row in classification.values()) / _NUM_CLASSES,
        "map50": sum(row["ap50"] for row in detection.values()) / _NUM_CLASSES,
        "miou": _ratio(sum(valid_ious), len(valid_ious)), "miou_num_classes": len(valid_ious),
        "image_count": image_count, "classification_threshold": _CLASS_THRESHOLD,
        "ap_candidate_threshold": _AP_THRESHOLD, "nms_iou": _NMS_IOU,
        "detection_count_threshold": _COUNT_THRESHOLD,
        "per_class": {"classification": classification, "detection": detection, "segmentation": segmentation},
    }


@torch.inference_mode()
def validate(backbone, heads, val_loader, device, amp_enabled=True):
    """Compute fixed-threshold macro F1, all-point mAP50 and global pixel mIoU."""
    device = torch.device(device)
    class_counts = np.zeros((4, _NUM_CLASSES), dtype=np.int64)
    detections = [[] for _ in VOC_CLASSES]
    gt_counts = np.zeros(_NUM_CLASSES, dtype=np.int64)
    confusion = np.zeros((_NUM_MASK_CLASSES, _NUM_MASK_CLASSES), dtype=np.int64)
    seen = set()
    backbone_training, heads_training = backbone.training, heads.training
    backbone.eval()
    heads.eval()
    try:
        for images, targets, geometry in val_loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled and device.type == "cuda"):
                outputs = heads(backbone(images), geometry)
            predictions = heads.predict(outputs, geometry, class_threshold=_CLASS_THRESHOLD,
                                        score_threshold=_AP_THRESHOLD, nms_iou=_NMS_IOU)
            if len(predictions) != len(targets) or len(targets) != len(geometry):
                raise ValueError("Validation batch has inconsistent lengths")
            present = torch.stack([p["class_present"] for p in predictions]).cpu().numpy()
            raw = torch.stack([t["class_labels"] for t in targets]).cpu().numpy()
            positive, negative = raw == 1, raw == -1
            class_counts += np.stack((present & positive, present & negative,
                                      ~present & negative, ~present & positive)).sum(axis=1)
            for prediction, target, geo in zip(predictions, targets, geometry):
                image_id = target["id"]
                if image_id in seen:
                    raise ValueError(f"Duplicate validation image: {image_id}")
                seen.add(image_id)
                _add_detections(prediction, target, geo.original_size, detections, gt_counts)
                # The ground-truth uint8 mask resides on CPU; copy only predicted indices back.
                truth = target["original_mask"].cpu().numpy()
                mask = prediction["mask"].cpu().numpy()
                if truth.shape != mask.shape or truth.shape != geo.original_size:
                    raise ValueError(f"Original-size segmentation shape mismatch for {image_id}")
                valid = truth != 255
                pairs = truth[valid].astype(np.int32) * _NUM_MASK_CLASSES + mask[valid]
                confusion += np.bincount(pairs, minlength=confusion.size).reshape(confusion.shape)
            del predictions, outputs, images
    finally:
        backbone.train(backbone_training)
        heads.train(heads_training)
    if not seen:
        raise ValueError("Empty validation split")
    return _summarize(class_counts, detections, gt_counts, confusion, len(seen))
