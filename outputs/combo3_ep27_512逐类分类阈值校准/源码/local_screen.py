import numpy as np
from class_fusion import fuse


def local_score(info, local, rule):
    base = fuse(info,rule["base"])
    response = np.asarray(local[rule["feature"]])
    region = 1. / (1. + np.exp(-np.clip((response-rule["center"])/8., -30,30)))
    weight = rule["weight"]
    return (1-weight)*base + weight*region
