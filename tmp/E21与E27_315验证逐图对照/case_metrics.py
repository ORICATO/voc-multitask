"""Per-image criteria and direction labels for the two model checkpoints."""
import numpy as np

from voc_kd_inputs.metrics import box_iou, confusion_matrix
from voc_kd_inputs.voc_heads import VOC_CLASSES


THRESHOLD = .50


def compare_flag(base, improved):
    if base and improved:
        return "both"
    if base:
        return "E21_only"
    if improved:
        return "E27_only"
    return "neither"


def classification_case(prediction, truth):
    guess = np.asarray(prediction, dtype=bool)
    labels = np.asarray(truth)
    missed = [VOC_CLASSES[i] for i in np.flatnonzero((labels == 1) & ~guess)]
    extra = [VOC_CLASSES[i] for i in np.flatnonzero((labels == -1) & guess)]
    return {"pass": not (missed or extra), "missed": missed, "extra": extra,
            "accepted": [VOC_CLASSES[i] for i in np.flatnonzero(guess & (labels != 0))]}


def detection_case(prediction, truth):
    labels, truth_labels = np.asarray(prediction["labels"]), np.asarray(truth["labels"])
    scores = np.asarray(prediction["scores"])
    sequence = np.argsort(-scores, kind="stable")
    keep = sequence[scores[sequence] >= THRESHOLD]
    overlaps = box_iou(prediction["boxes"][keep], truth["boxes"])
    overlaps[labels[keep, None] != truth_labels[None, :]] = -1
    taken = np.zeros(len(truth_labels), dtype=bool)
    matched, extra = [], []
    for candidate, pair in zip(keep, overlaps, strict=True):
        i = int(pair.argmax()) if len(pair) else -1
        if i >= 0 and pair[i] >= THRESHOLD and not taken[i]:
            matched.append(int(candidate))
            taken[i] = True
        else:
            extra.append(int(candidate))
    count = int(taken.sum())
    return {"pass": bool(taken.all()) and not extra,
            "tp": count, "fp": len(extra), "fn": len(taken) - count,
            "matched_targets": taken.astype(int).tolist(),
            "missing_classes": [VOC_CLASSES[truth_labels[i] - 1] for i in np.flatnonzero(~taken)],
            "extra_classes": [VOC_CLASSES[labels[i] - 1] for i in extra],
            "boxes": [{"xyxy": prediction["boxes"][i].tolist(), "class_id": int(labels[i]),
                       "confidence": float(scores[i]), "matched": int(i) in matched} for i in keep]}


def segmentation_case(prediction, truth):
    mat = confusion_matrix([prediction], [truth])
    diagonal = np.diag(mat)
    union = mat.sum(axis=0) + mat.sum(axis=1) - diagonal
    present = union[1:] > 0
    if not mat.sum():
        miou = None
    elif present.any():
        miou = float((diagonal[1:][present] / union[1:][present]).mean())
    else:
        miou = 1.
    return {"foreground_iou": miou, "pass": miou is not None and miou >= THRESHOLD}
