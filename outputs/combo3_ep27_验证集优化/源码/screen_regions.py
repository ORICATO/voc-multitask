import argparse
import csv
import json
import itertools
import time

import numpy as np

from components import component_info, integrate
from det_screen import apply_detection
from evaluation import OUT, CACHE, ap_for_boxes, save_csv, validation_groups
from fusion import cached_rows, val_ids
from quality import add_models, extract_quality, load_models


def top_configs(size):
    results=[]
    for path in OUT.glob("detection_*.csv"):
        with path.open(encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                if int(row["size"]) != size:
                    continue
                results.append(dict(size=size, vote=int(row["vote"]), spec=json.loads(row["spec"]),
                                    nms=float(row["nms"]), threshold=float(row["threshold"]),
                                    **{g:float(row[g]) for g in ("all","dev","hold")}))
    return {
        "full":max(results,key=lambda r:r["all"]),
        "simple":max((r for r in results if r["spec"][5]=="none"),key=lambda r:r["all"]),
        "dev":max(results,key=lambda r:r["dev"]),
    }


def eval_regions(size,mode,models):
    options=top_configs(size)
    config=options[mode]
    keys=("p","mask","labels","scores","boxes","level","shape","gt_labels","gt_boxes")
    values,truth,info=[],[],[]
    for row in cached_rows(size,keys):
        values.append(extract_quality(row,config["nms"],config["threshold"]))
        truth.append({"boxes":row["gt_boxes"],"labels":row["gt_labels"]})
        info.append((row["mask"],row["p"]))
    add_models(values,models)
    dets=[apply_detection(r,config) for r in values]
    properties=[component_info(mask,det,p) for det,(mask,p) in zip(dets,info,strict=True)]
    groups=validation_groups(val_ids())
    stats=[]
    settings = list(itertools.product((0.,.10,.25), (0.,.12,.25), (0.,.25,.5), (.40,)))
    settings.extend((0.,0.,supply,cutoff) for supply in (.10,.30,.70) for cutoff in (.25,.50,.65))
    for spec in settings:
        adjusted = [integrate(det,feat,spec) for det,feat in zip(dets,properties,strict=True)]
        measurements={g:float(ap_for_boxes([adjusted[i] for i in ix],[truth[i] for i in ix]).mean())
                      for g,ix in groups.items()}
        stats.append({"size":size,"mode":mode,"detector":json.dumps(config),"component":json.dumps(spec),**measurements})
    assert abs(stats[0]["all"]-config["all"])<1.e-6
    print(size,mode, "original", round(config["all"],6),"best",
          {k:v for k,v in max(stats,key=lambda r:r["all"]).items() if k!="detector"},flush=True)
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes",nargs="+",type=int,default=[512,608,480,544,576])
    parser.add_argument("--mode",choices=("full","simple","dev"),default="full")
    args = parser.parse_args()
    out=[]
    models=load_models()
    for size in args.sizes:
        out.extend(eval_regions(size,args.mode,models))
        save_csv(OUT / f"regions_{args.mode}.csv",out)
