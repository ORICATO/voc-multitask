import numpy as np


def propose(w, b, pos, neg):
    # Approximate pairwise rank dominance using five class quantiles per feature.
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    positive = np.quantile(pos, levels, axis=0)
    negative = np.quantile(neg, levels, axis=0)
    votes = np.sign(positive[:, None, :] - negative[None, :, :]).mean(axis=(0, 1))
    span = np.maximum(positive[-1], negative[-1]) - np.minimum(positive[0], negative[0])
    active = span > 0.0
    if not np.any(active):
        return np.zeros_like(span), 0.0
    floor = 0.5 * np.median(span[active])
    dw = votes / np.maximum(span, floor)
    db = -0.5 * (np.median(pos @ dw) + np.median(neg @ dw))
    return dw, float(db)
