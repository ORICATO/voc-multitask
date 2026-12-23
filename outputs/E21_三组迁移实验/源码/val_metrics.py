"""Paired VOC metrics. All geometry uses continuous edges in original image pixels."""
import csv
import numpy as np


def save_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def average_f1(pred, truth):
    positive = truth == 1
    valid = truth != 0
    guess = np.asarray(pred, dtype=bool) & valid
    tp = (guess & positive).sum(axis=-2)
    return 2 * tp / np.maximum(1, guess.sum(axis=-2) + positive.sum(axis=-2))


def confusion(mask, target):
    valid = target != 255
    codes = target[valid].astype(np.int32) * 21 + mask[valid]
    return np.bincount(codes, minlength=441).reshape(21, 21)


def mask_scores(matrix):
    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    union = matrix.sum(-2) + matrix.sum(-1) - tp
    scores = tp / np.maximum(union, 1)
    return scores.sum(-1) / np.maximum(1, (union > 0).sum(-1)), scores


def quantize_boxes(boxes, shape):
    h, w = shape
    result = np.concatenate((np.floor(boxes[:, :2]), np.ceil(boxes[:, 2:])), axis=1)
    result = np.clip(result, 0, [w, h, w, h])
    return result, ((result[:, 2:] - result[:, :2]) >= 2).all(axis=1)


def overlaps(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    cross = np.maximum(hi - lo, 0).prod(axis=-1)
    sa = (a[:, 2:] - a[:, :2]).prod(axis=1)
    sb = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return cross / np.maximum(sa[:, None] + sb[None, :] - cross, 1e-9)


def match_one_image(det, gt, threshold=.5, unmatched=False):
    """Return GT index per prediction for a stable, score-ordered VOC pairing."""
    iou = overlaps(np.asarray(det["boxes"], dtype=np.float64), np.asarray(gt["boxes"], dtype=np.float64))
    iou[det["labels"][:, None] != gt["labels"][None, :]] = -1
    out = np.full(len(iou), -1, np.int32)
    if not iou.size:
        return out
    order = np.argsort(-det["scores"], kind="stable")
    if unmatched:
        for i in order:
            j = iou[i].argmax()
            if iou[i, j] >= threshold:
                out[i] = j
                iou[:, j] = -1
    else:
        j = iou.argmax(1)
        valid = order[iou[order, j[order]] >= threshold]
        _, first = np.unique(j[valid], return_index=True)
        out[valid[first]] = j[valid[first]]
    return out


def ap_from_matches(scores, labels, correct, gt_counts):
    label_ap = np.zeros(20)
    order = np.argsort(-scores, kind="stable")
    ordered_labels = labels[order]
    for k in range(1, 21):
        hits = correct[order[ordered_labels == k]]
        if gt_counts[k] and hits.any():
            rank = np.flatnonzero(hits) + 1
            precision = np.arange(1, len(rank) + 1) / rank
            label_ap[k - 1] = np.maximum.accumulate(precision[::-1]).sum() / gt_counts[k]
    return label_ap


def ap_for_boxes(predictions, truth, threshold=.5, unmatched=False):
    matched = [match_one_image(a, b, threshold, unmatched) >= 0 for a,b in zip(predictions, truth, strict=True)]
    return ap_from_matches(np.concatenate([d["scores"] for d in predictions]),
                           np.concatenate([d["labels"] for d in predictions]), np.concatenate(matched),
                           np.bincount(np.concatenate([g["labels"] for g in truth]).astype(int), minlength=21))
