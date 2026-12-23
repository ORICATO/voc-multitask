"""Screen voting and quality scores on fixed validation boxes. No test split is read."""
import argparse
import itertools
import json
import time

import numpy as np

from evaluation import CACHE, OUT, ap_for_boxes, overlaps, save_csv, save_json, validation_groups
from fusion import cached_rows, val_ids
from quality import add_models, extract_quality, load_models


def combine(det, spec):
    a, support_scale, image, density, quality, fitted, inside = spec
    ratio = det["support"] if not inside else det["inner"]
    score = det["scores"] * ((1-a)+a*np.sqrt(np.minimum(1,ratio/support_scale)))
    if image:
        score = score * ((1-image) + image*np.sqrt(det["prob"]))
    if density:
        score = score * ((1-density) + density*np.minimum(1, np.sqrt(det["mass"]/3)))
    if quality:
        q = np.clip(det["iou"] if fitted == "iou" else det["hit"],1.e-6,1.)
        score = score * ((1-quality) + quality*q)
    return score


def box_options(det):
    return np.concatenate([det["boxes"][None], det["votes"], (det["votes"]+det["boxes"][None])*.5],axis=0)


def apply_detection(det, bundle):
    return {"boxes":box_options(det)[bundle["vote"]], "labels":det["labels"],
            "scores":combine(det,bundle["spec"])}


def options():
    yield (.50,.25,0.,0.,0.,"none",False)
    for alpha,scale,cls,density,learned in itertools.product((.25,.5,.75),(.10,.25), (0.,.15,.35),
                                                            (0.,.20), ("none","hit","iou")):
        for weight in ((0.,) if learned=="none" else (.30,.65)):
            yield (alpha,scale,cls,density,weight,learned,False)
    for alpha,scale,cls,density in itertools.product((.25,.50,.75),(.10,.25), (0.,.15,.35), (0.,.20)):
        yield (alpha,scale,cls,density,0.,"none",True)
    yield (0.,.25,0.,0.,0.,"none",False)


def box_matches(det, gt, offset):
    boxes = box_options(det).astype(np.float64)
    nb = boxes.shape[1]
    if not nb or not len(gt["boxes"]):
        return np.full((len(boxes),nb),-1,dtype=int)
    match = overlaps(boxes.reshape(-1,4), gt["boxes"].astype(np.float64)).reshape(len(boxes),nb,-1)
    match[:,det["labels"][:,None] != gt["labels"][None,:]] = -1
    best = match.argmax(2)
    return np.where(match.max(2)>=.50,offset+best,-1)


def fast_aps(scores, labels, matches, gt_labels):
    """Per ranking, find the earliest prediction for every same-class IoU>=.5 target."""
    m = np.zeros((len(scores),len(matches)),dtype=np.float64)
    for cls in range(1,21):
        gt = np.flatnonzero(gt_labels==cls)
        if not len(gt):
            continue
        indices = np.flatnonzero(labels==cls)
        if not len(indices):
            continue
        ranks = np.argsort(-scores[:,indices],axis=1,kind="stable")
        inverse = np.empty_like(ranks)
        np.put_along_axis(inverse,ranks,np.arange(1,len(indices)+1)[None,:],axis=1)
        targets = matches[:,indices]
        for k,matched in enumerate(targets):
            valid = np.flatnonzero(matched>=0)
            if not len(valid):
                continue
            ordered = valid[np.argsort(matched[valid])]
            _, starts = np.unique(matched[ordered],return_index=True)
            earliest = np.minimum.reduceat(inverse[:,ordered],starts,axis=1)
            earliest.sort(axis=1)
            precision = np.arange(1,earliest.shape[1]+1)[None,:]/earliest
            m[:,k] += np.maximum.accumulate(precision[:,::-1],axis=1).sum(axis=1)/len(gt)
    return m / 20


def bundle_scores(dets, truth, groups, settings):
    join = {k:np.concatenate([x[k] for x in dets]) for k in ("scores","labels","support","inner","mass","prob","hit","iou")}
    scores = np.stack([combine(join, spec) for spec in settings])
    gt = np.concatenate([x["labels"] for x in truth])
    offsets = np.cumsum([0]+[len(x["labels"]) for x in truth])
    pairs = np.concatenate([box_matches(det, t, int(start)) for det,t,start in zip(dets,truth,offsets)],axis=1)
    det_image = np.repeat(np.arange(len(dets)),[len(x["scores"]) for x in dets])
    gt_image = np.repeat(np.arange(len(truth)),[len(x["labels"]) for x in truth])
    result = {}
    for g,idx in groups.items():
        valid = np.isin(det_image,idx)
        result[g] = fast_aps(scores[:,valid],join["labels"][valid],pairs[:,valid],gt[np.isin(gt_image,idx)])
    return result


def search(size,nms,threshold,models):
    settings = list(dict.fromkeys(options()))
    groups = validation_groups(val_ids())
    started = time.monotonic()
    dets, gt = [], []
    keys=("p","mask","labels","scores","boxes","level","shape","gt_labels","gt_boxes")
    for row in cached_rows(size,keys):
        dets.append(extract_quality(row,nms,threshold))
        gt.append({"boxes":row["gt_boxes"],"labels":row["gt_labels"]})
    add_models(dets,models)
    scores = bundle_scores(dets,gt,groups,settings)
    records=[]
    for spec_index,spec in enumerate(settings):
        for vote in range(11):
            records.append({"size":size,"nms":nms,"threshold":threshold,"vote":vote,
                            "spec":json.dumps(spec),**{g:float(value[spec_index,vote]) for g,value in scores.items()}})
    best = max(records,key=lambda r:r["all"])
    chosen = max(records,key=lambda r:r["dev"])
    for check in (records[0],best,chosen):
        item = {"vote":check["vote"],"spec":json.loads(check["spec"])}
        actual = ap_for_boxes([apply_detection(det,item) for det in dets],gt).mean()
        assert abs(actual-check["all"])<1.e-9, (actual,check)
    print(f"{size} nms={nms} {len(records)} trials {time.monotonic()-started:.1f}s",best,"dev lead",chosen,flush=True)
    return records


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes",nargs="+",type=int,default=[512,480,544,608,576,448,416])
    parser.add_argument("--nms",type=float,default=.50)
    parser.add_argument("--threshold",type=float,default=.05)
    parser.add_argument("--suffix",default="")
    args = parser.parse_args()
    models=load_models()
    results=[]
    for size in args.sizes:
        results += search(size,args.nms,args.threshold,models)
        save_csv(OUT / f"detection_{args.nms}_{args.threshold}{args.suffix}.csv",results)
