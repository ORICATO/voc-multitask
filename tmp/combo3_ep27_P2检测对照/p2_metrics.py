"""Ground-truth coverage and one-to-one matching for the P2 comparison."""
import numpy as np

from voc_kd_inputs.metrics import box_iou


def small_targets(boxes, original_size):
    boxes = np.asarray(boxes).reshape(-1, 4)
    wh = boxes[:, 2:] - boxes[:, :2]
    return wh.prod(axis=1) * (512 / max(original_size)) ** 2 < 32 ** 2


def match_ground_truth(prediction, truth, threshold=.50):
    """Use the course AP matcher and return a Boolean for each target."""
    truth_labels = np.asarray(truth["labels"])
    matched = np.zeros(len(truth_labels), dtype=bool)
    if not len(matched) or not len(prediction["labels"]):
        return matched
    pairwise = box_iou(prediction["boxes"], truth["boxes"])
    pairwise[np.asarray(prediction["labels"])[:, None] != truth_labels[None, :]] = -1
    best = pairwise.argmax(axis=1)
    qualified = pairwise[np.arange(len(best)), best] >= threshold
    for row in np.argsort(-np.asarray(prediction["scores"]), kind="stable"):
        if qualified[row]:
            matched[best[row]] = True
    return matched
