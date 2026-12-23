"""Task metrics with the VOC conventions used in the report."""
import numpy as np


def macro_f1(probabilities, class_labels, threshold=0.5, num_classes=20):
    """Per-class F1 over images, difficult labels (0) excluded, then mean."""
    predicted = np.asarray(probabilities) >= threshold
    labels = np.asarray(class_labels)
    scores = []
    for c in range(num_classes):
        tp = fp = fn = 0
        for i in range(labels.shape[0]):
            truth = labels[i, c]
            if truth == 0:
                continue
            positive = truth == 1
            guess = bool(predicted[i, c])
            if guess and positive:
                tp += 1
            elif guess and not positive:
                fp += 1
            elif positive and not guess:
                fn += 1
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2.0 * tp / denominator)
    return float(np.mean(scores))


def box_iou(a, b):
    """IoU matrix between [N,4] and [M,4] continuous XYXY boxes."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(bottom_right - top_left, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def voc_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    index = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[index + 1] - mrec[index]) * mpre[index + 1]))


def detection_map(predictions, ground_truths, iou_threshold=0.5, num_classes=20):
    """All-point VOC AP@0.5 averaged over the 20 foreground classes."""
    aps = []
    for c in range(1, num_classes + 1):
        records = []
        for image_index, prediction in enumerate(predictions):
            labels = np.asarray(prediction["labels"])
            boxes = np.asarray(prediction["boxes"])
            scores = np.asarray(prediction["scores"])
            keep = labels == c
            for box, score in zip(boxes[keep], scores[keep]):
                records.append((float(score), image_index, box))
        records.sort(key=lambda item: -item[0])
        gt_boxes = []
        used = []
        positives = 0
        for truth in ground_truths:
            labels = np.asarray(truth["labels"])
            boxes = np.asarray(truth["boxes"])
            selected = boxes[labels == c]
            gt_boxes.append(selected)
            used.append(np.zeros(len(selected), dtype=bool))
            positives += len(selected)
        if positives == 0:
            aps.append(0.0)
            continue
        tp, fp = [], []
        for _, image_index, box in records:
            candidates = gt_boxes[image_index]
            if len(candidates) == 0:
                tp.append(0)
                fp.append(1)
                continue
            overlaps = box_iou(box[None, :], candidates)[0]
            best = int(np.argmax(overlaps))
            if overlaps[best] >= iou_threshold and not used[image_index][best]:
                used[image_index][best] = True
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)
        cumulative_tp = np.cumsum(tp)
        cumulative_fp = np.cumsum(fp)
        recall = cumulative_tp / positives
        precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
        aps.append(voc_ap(recall, precision))
    return float(np.mean(aps)), aps


def confusion_matrix(predictions, ground_truths, num_classes=21, ignore=255):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for prediction, truth in zip(predictions, ground_truths):
        prediction = np.asarray(prediction, dtype=np.int64).ravel()
        truth = np.asarray(truth, dtype=np.int64).ravel()
        valid = truth != ignore
        indices = truth[valid] * num_classes + prediction[valid]
        matrix += np.bincount(indices, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes)
    return matrix


def mean_iou(predictions, ground_truths, num_classes=21, ignore=255):
    matrix = confusion_matrix(predictions, ground_truths, num_classes, ignore)
    ious = []
    for c in range(num_classes):
        tp = matrix[c, c]
        fp = matrix[:, c].sum() - tp
        fn = matrix[c, :].sum() - tp
        union = tp + fp + fn
        if union > 0:
            ious.append(tp / union)
    return float(np.mean(ious)), ious
