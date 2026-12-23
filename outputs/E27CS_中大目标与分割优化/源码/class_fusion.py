import numpy as np


def fuse(info, spec):
    p = info["image"]
    d = info["maximum"]
    supported = info[spec["gate"]]
    area = np.sqrt(np.minimum(info["area"] / .04, 1))
    weight, inside, mask = spec["image"],spec["supported"],spec["area"]
    if spec["kind"] == "linear":
        return weight*p + inside*supported + mask*area + (1.-weight-inside-mask)*d
    if spec["kind"] == "union":
        return np.maximum.reduce((p*weight,d*(1.-inside),supported,area*mask))
    if spec["kind"] == "blend":
        strongest = np.maximum(d*(1.-inside),supported)
        return strongest + weight*p*(1-strongest) + mask*area*(1.-p)
    raise ValueError(spec["kind"])
