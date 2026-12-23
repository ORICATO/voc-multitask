import numpy as np


def propose(w, b, pos, neg):
    # Shrink the diagonal within-class covariance toward an isotropic ridge.
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    positive = pos.mean(axis=0)
    negative = neg.mean(axis=0)
    difference = positive - negative
    variance = 0.5 * (pos.var(axis=0) + neg.var(axis=0))
    ridge = np.mean(variance + 0.25 * difference ** 2)
    if ridge == 0.0:
        return np.zeros_like(difference), 0.0
    dw = difference / (0.75 * variance + 0.25 * ridge)
    db = -0.5 * np.dot(positive + negative, dw)
    return dw, float(db)
