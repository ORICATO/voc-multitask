import numpy as np


def select_boxes(boxes, scores, labels, threshold, *, floor=-np.inf, soft=False, limit=100):
    scores = np.asarray(scores, dtype=np.float32).copy()
    live = np.flatnonzero(scores >= floor)
    if not soft:
        live = live[np.argsort(-scores[live], kind="stable")]
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    selected = []
    while len(live) and len(selected) < limit:
        if soft:
            best = int(scores[live].argmax())
            chosen, rest = live[best], np.delete(live, best)
        else:
            chosen, rest = live[0], live[1:]
        selected.append(chosen)
        if not len(rest) or len(selected) == limit:
            break
        top = np.maximum(boxes[chosen, :2], boxes[rest, :2])
        bottom = np.minimum(boxes[chosen, 2:], boxes[rest, 2:])
        intersection = np.prod(np.maximum(bottom - top, 0), axis=1)
        union = areas[chosen] + areas[rest] - intersection
        overlaps = (labels[rest] == labels[chosen]) & (intersection > np.float32(threshold) * union)
        if soft:
            affected = rest[overlaps]
            scores[affected] *= 1. - intersection[overlaps] / union[overlaps]
            live = rest[scores[rest] >= floor]
        else:
            live = rest[~overlaps]
    keep = np.asarray(selected, dtype=np.int64)
    return keep, scores[keep]
