import numpy as np


def propose(w, b, pos, neg):
    # Equal class weights keep the edit independent of the sampling ratio.
    positive = np.mean(pos, axis=0, dtype=np.float64)
    negative = np.mean(neg, axis=0, dtype=np.float64)
    dw = positive - negative
    db = -0.5 * np.dot(positive + negative, dw)
    return dw, float(db)
