import numpy as np


def propose(w, b, pos, neg):
    # Emphasize hard examples and damp the component already scored by the head.
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    positive_scores = pos @ w
    negative_scores = neg @ w
    positive_weights = 1.0 + (positive_scores <= np.median(positive_scores))
    negative_weights = 1.0 + (negative_scores >= np.median(negative_scores))
    positive = np.average(pos, axis=0, weights=positive_weights)
    negative = np.average(neg, axis=0, weights=negative_weights)
    dw = positive - negative
    length = np.linalg.norm(w)
    if length > 0.0:
        old_direction = w / length
        dw -= 0.75 * np.dot(dw, old_direction) * old_direction
    db = -0.5 * np.dot(positive + negative, dw)
    return dw, float(db)
