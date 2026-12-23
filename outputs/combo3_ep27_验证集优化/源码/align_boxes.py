"""Screen a bounded box-size correction with shared, dev-calibrated and validation-calibrated choices."""
import argparse
import json
import time

import numpy as np

from branch_search import blend_detections, render_detections, score
from evaluation import CACHE, OUT, ap_for_boxes, save_csv, save_json, validation_groups
from fusion import cached_rows, val_ids
from quality import add_models, extract_quality, load_models


def aligned(det, shape, scales):
    boxes = det["boxes"]
    ratio = np.array(scales,dtype=np.float32)[det["labels"]-1,None]
    center = (boxes[:,:2]+boxes[:,2:])/2.
    half = (boxes[:,2:]-boxes[:,:2])/2.
    h,w = shape
    result = np.where(ratio==1.,boxes,np.c_[center-half*ratio,center+half*ratio])
    return {**det,"boxes":np.clip(result,0,[w,h,w,h]).astype(np.float32)}


def decode_variants(rows, catalogs, models):
    selections = {}
    for k,item in enumerate(catalogs):
        key = (item["nms"],item["threshold"])
        selections.setdefault(key, []).append(k)
    options = [{} for _ in rows]
    for (nms,thr),keys in selections.items():
        features = [extract_quality(row,nms,thr) for row in rows]
        if any(catalogs[k]["spec"][4] for k in keys):
            add_models(features,models)
        for i,(r,f) in enumerate(zip(rows,features,strict=True)):
            for k in keys:
                options[i][k] = render_detections(f,r,catalogs[k])
    return options


def compact_catalog(catalog, choice):
    indexes = sorted(set(choice))
    return {"recipes":[catalog[k] for k in indexes],"choice":[indexes.index(k) for k in choice]}


def make_plans(size):
    pack = json.loads((CACHE/f"det_options_{size}.json").read_text())
    catalog, options = pack["catalog"],pack["options"]
    plans={}
    for name in ("all","dev"):
        best = max((x for x in options if x["scheme"]==name),key=lambda x:x["all"])
        plans[name]=compact_catalog(catalog,best["policy"])
    plans["simple"] = compact_catalog(catalog,[1]*20)
    plans["shared"] = compact_catalog(catalog,[0]*20)
    return plans


def search(size, models):
    start=time.monotonic()
    groups=validation_groups(val_ids())
    plans=make_plans(size)
    keys=("p","mask","labels","scores","boxes","level","shape","gt_labels","gt_boxes")
    images=list(cached_rows(size,keys))
    truth=[{"boxes":row["gt_boxes"],"labels":row["gt_labels"]} for row in images]
    shapes=[row["shape"] for row in images]
    catalog=[]
    for plan in plans.values():
        for r in plan["recipes"]:
            if r not in catalog:
                catalog.append(r)
    values=decode_variants(images,catalog,models)
    scale_grid=(1.,.98,1.02,.96,1.04,.94,1.06,.92,1.08)
    out=[]
    for name,plan in plans.items():
        selected=[catalog.index(plan["recipes"][idx]) for idx in plan["choice"]]
        dets=[blend_detections(candidate,selected) for candidate in values]
        results=[]
        for sc in scale_grid:
            local = [aligned(d,shape,[sc]*20) for d,shape in zip(dets,shapes)]
            perf,aps=score(local,truth,shapes,groups)
            results.append((perf,aps))
            out.append({"size":size,"scheme":name,"scaling":"shared","scales":[sc]*20,**perf})
        for fit in ("dev","all"):
            ap=np.array([values[fit] for _,values in results])
            best=ap.argmax(0)
            for minimum in (.0,.01,.025):
                chosen=np.where(ap.max(0)>ap[0]+minimum,best,0)
                scales=np.array(scale_grid)[chosen].tolist()
                local=[aligned(d,shape,scales) for d,shape in zip(dets,shapes)]
                perf,_=score(local,truth,shapes,groups)
                out.append({"size":size,"scheme":name,"scaling":fit,"min_gain":minimum,"scales":scales,**perf})
    for scheme in ("all","dev","simple"):
        best=max((r for r in out if r["scheme"]==scheme and r["scaling"] in ("shared",scheme)),key=lambda r:r["all"])
        print(size,scheme,best["scaling"],{k:round(best[k],5) for k in ("dev","hold","all","all_small","ap75")},flush=True)
    save_json(CACHE/f"box_alignment_{size}.json", {"plans":plans,"options":out})
    print("seconds",round(time.monotonic()-start,1),flush=True)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sizes",type=int,nargs="+",default=[512,608,544,480,576])
    args=parser.parse_args()
    models=load_models()
    results=[]
    for size in args.sizes:
        results += search(size,models)
        save_csv(OUT/f"box_alignment_{args.sizes[0]}.csv",results)
