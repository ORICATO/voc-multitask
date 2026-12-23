"""Explore low-confidence small-box recovery behind the primary detections."""
import argparse
import json
import time

import numpy as np

from align_boxes import aligned, decode_variants
from branch_search import blend_detections, score
from evaluation import CACHE, OUT, overlaps, save_csv, validation_groups
from fusion import cached_rows, mask_ratio, val_ids
from quality import load_models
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


def screen(size):
    plans=json.loads((OUT/"validation_candidates.json").read_text())
    plan=plans[f"all_{size}"]["detection"]
    keys=("p","mask","labels","scores","boxes","level","shape","gt_labels","gt_boxes")
    images=list(cached_rows(size,keys))
    decoded=decode_variants(images,plan["recipes"],load_models())
    original=[aligned(blend_detections(c,plan["choice"]),r["shape"],plan["scales"])
              for c,r in zip(decoded,images)]
    pools=[build_pool(row) for row in images]
    gt=[{"boxes":row["gt_boxes"],"labels":row["gt_labels"]} for row in images]
    groups=validation_groups(val_ids())
    records=[]
    for spec in [(0,.5,.5)]+[(limit,overlap,factor) for limit in (5,10,20,30)
                              for overlap in (.45,.60,.75) for factor in (.25,.60)]:
        dets=[recover(d,pool,spec) for d,pool in zip(original,pools)]
        perf,_=score(dets,gt,[r["shape"] for r in images],groups)
        records.append({"size":size,"budget":spec[0],"overlap":spec[1],"factor":spec[2],**perf})
    print("base",records[0],"coverage",max(records,key=lambda r:(r["all_small"],r["all"])),
          "best AP",max(records,key=lambda r:r["all"]),flush=True)
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sizes",type=int,nargs="+",default=[576,544,608,512])
    args=parser.parse_args()
    records=[]
    for size in args.sizes:
        records.extend(screen(size))
        save_csv(OUT/f"small_recovery_{args.sizes[0]}.csv",records)
