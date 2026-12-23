"""Explore class-dependent box refinement and suppression using globally fixed recipes."""
import argparse
import csv
import json
import time

import numpy as np

from components import component_info, integrate
from det_screen import apply_detection
from evaluation import CACHE, OUT, ap_for_boxes, match_one_image, save_csv, save_json, validation_groups
from fusion import cached_rows, val_ids
from quality import add_models, extract_quality, load_models


def catalog(size):
    recipes=[]
    for mode in ("full","simple"):
        with (OUT/f"regions_{mode}.csv").open(encoding="utf-8-sig") as file:
            row=max((r for r in csv.DictReader(file) if int(r["size"])==size),key=lambda r:float(r["all"]))
        detector=json.loads(row["detector"])
        recipes.append({**{k:detector[k] for k in ("vote","spec","nms","threshold")},
                        "component":json.loads(row["component"])})
    for nms in (.40,.45,.50,.55):
        for vote in (0,8,10):
            recipes.append({"vote":vote,"spec":[.75,.25,.15,.20,.30,"iou",False],"nms":nms,"threshold":.05,
                            "component":[.15,0.,0.,.40]})
    for nms in (.40,.45,.50):
        for vote in (0,8):
            recipes.append({"vote":vote,"spec":[.75,.25,.15,.20,.65,"hit",False],"nms":nms,"threshold":.025,
                            "component":[.25,0.,0.,.40]})
    for nms in (.5,.55):
        for vote in (0,8):
            recipes.append({"vote":vote,"spec":[.50,.25,0.,0.,0.,"none",False],"nms":nms,"threshold":.05,
                            "component":[0.,0.,0.,.40]})
    return recipes


def render_detections(det, image, recipe):
    voted = apply_detection(det, recipe)
    if not any(recipe["component"][:3]):
        return voted
    cinfo = component_info(image["mask"],voted,image["p"])
    return integrate(voted,cinfo,recipe["component"])


def blend_detections(options, selected):
    # Apply one rule per predicted category, then restore the common image budget.
    by_label=np.asarray(selected,dtype=int)
    categories, boxes, scores=[],[],[]
    for j in np.unique(by_label):
        det=options[int(j)]
        keep=by_label[det["labels"]-1] == j
        categories.append(det["labels"][keep])
        boxes.append(det["boxes"][keep])
        scores.append(det["scores"][keep])
    total=np.concatenate(scores)
    top=np.argsort(-total,kind="stable")[:100]
    return {"labels":np.concatenate(categories)[top],"boxes":np.concatenate(boxes)[top],"scores":total[top]}


def score(dets,gt,sizes,groups):
    signals={}
    by_class={}
    for name,ix in groups.items():
        out=[dets[i] for i in ix]
        truth=[gt[i] for i in ix]
        ap50=ap_for_boxes(out,truth)
        small,total=0,0
        for i in ix:
            wh=gt[i]["boxes"][:,2:]-gt[i]["boxes"][:,:2]
            is_small=wh.prod(1)*(512/max(sizes[i]))**2 < 1024
            if not np.any(is_small):
                continue
            match=match_one_image(dets[i],gt[i])
            small+=int(is_small[match[match>=0]].sum())
            total+=int(is_small.sum())
        by_class[name]=ap50
        signals[name]=float(ap50.mean())
        signals[name+"_small"]=small
        signals[name+"_targets"]=total
        if name=="all":
            signals["ap75"]=float(ap_for_boxes(out,truth,.75).mean())
    return signals,by_class


def search(size, models):
    start=time.monotonic()
    groups=validation_groups(val_ids())
    recipes=catalog(size)
    gt, images, sizes=[],[],[]
    keys=("p","mask","labels","scores","boxes","level","shape","gt_labels","gt_boxes")
    for row in cached_rows(size,keys):
        images.append(row)
        gt.append({"boxes":row["gt_boxes"],"labels":row["gt_labels"]})
        sizes.append(row["shape"])
    results=[]
    all_dets={}
    ap_by_group=[]
    for nms,thr in sorted({(r["nms"],r["threshold"]) for r in recipes}):
        quality=[extract_quality(row,nms,thr) for row in images]
        add_models(quality,models)
        for k,r in enumerate(recipes):
            if (r["nms"],r["threshold"]) != (nms,thr):
                continue
            all_dets[k]=[render_detections(value,row,r) for value,row in zip(quality,images,strict=True)]
        del quality
    for j in range(len(recipes)):
        perf,aps=score(all_dets[j],gt,sizes,groups)
        results.append({"size":size,"scheme":"shared","shared_index":j,"policy":[j]*20,**perf})
        ap_by_group.append(aps)
    for group in ("dev","all"):
        arrays=np.stack([r[group] for r in ap_by_group])
        candidate=arrays.argmax(0)
        for min_gain in (.0,.01,.025,.05):
            chosen=np.where(arrays.max(0)>arrays[0]+min_gain,candidate,0)
            detections=[blend_detections({k:all_dets[k][i] for k in set(chosen)},chosen)
                        for i in range(len(images))]
            perf,_=score(detections,gt,sizes,groups)
            results.append({"size":size,"scheme":group,"shared_index":None,"min_gain":min_gain,
                            "policy":chosen.tolist(),**perf})
    save_json(CACHE/f"det_options_{size}.json",{"catalog":recipes,"options":results})
    for kind in ("shared","dev","all"):
        best=max((r for r in results if r["scheme"]==kind),key=lambda r:r["all"])
        print(size,kind,{k:round(best[k],5) for k in ("all","all_small","ap75","dev","hold")}, flush=True)
    print("seconds",round(time.monotonic()-start,1),flush=True)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sizes",type=int,nargs="+",default=[512,608,544,480,576])
    args=parser.parse_args()
    models=load_models()
    report=[]
    for size in args.sizes:
        report.extend(search(size,models))
        save_csv(OUT/f"box_policies_{args.sizes[0]}.csv",report)
