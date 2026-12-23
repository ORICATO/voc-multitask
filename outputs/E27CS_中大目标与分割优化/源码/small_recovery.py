import numpy as np
from evaluation import overlaps
from fusion import mask_ratio
from suppression import select_boxes


def build_pool(row):
    boxes = row["boxes"]
    ratio = (512/max(row["shape"]))**2
    small = ((boxes[:,2:]-boxes[:,:2]).prod(1)*ratio < 48**2)
    ids = np.flatnonzero(small)
    top = ids[np.argsort(-row["scores"][ids],kind="stable")[:1500]]
    pool = {key:row[key][top] for key in ("boxes","scores","labels")}
    if not len(top):
        return pool
    support = mask_ratio(row["mask"],pool["boxes"],pool["labels"])
    pool["scores"] = pool["scores"]*(.65+.35*np.minimum(1,4*support)**.5)
    return pool


def recover(det, pool, spec):
    budget, duplicate_limit, scale = spec
    if not budget or not len(pool["boxes"]):
        return det
    # Protect all strong boxes and keep a fixed total budget per image.
    protected = (det["scores"]>=.05)
    reserve = min(budget,100-int(protected.sum()))
    if reserve <= 0:
        return det
    order = np.argsort(-det["scores"],kind="stable")[:100-reserve]
    cross = overlaps(pool["boxes"],det["boxes"][order])
    cross[pool["labels"][:,None]!=det["labels"][order][None,:]] = 0.
    eligible = cross.max(1,initial=0)<duplicate_limit
    remaining = np.flatnonzero(eligible)
    if not len(remaining):
        return det
    keep,_ = select_boxes(pool["boxes"][remaining],pool["scores"][remaining],
                          pool["labels"][remaining],duplicate_limit,limit=reserve)
    fresh = remaining[keep]
    scores = np.r_[det["scores"][order],np.minimum(.049,pool["scores"][fresh]*scale)]
    return {"scores":scores, "boxes":np.concatenate((det["boxes"][order],pool["boxes"][fresh])),
            "labels":np.r_[det["labels"][order],pool["labels"][fresh]]}
