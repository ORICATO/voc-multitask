"""Fit bounded additive segmentation logit corrections on a designated calibration set."""
import json
import time

import numpy as np
import torch

from cache_raw import setup
from evaluation import CACHE, OUT, validation_groups, save_json, save_csv, confusion, mask_scores
from fusion import val_ids, cached_rows
from refine_seg import penalties
from segment_screen import context
from semantic_prior import build_prior


def choose_segmentation(size):
    rows = []
    import csv
    for folder in ("refinement","consensus"):
        with (OUT / f"segmentation_{folder}.csv").open(encoding="utf-8-sig") as file:
            for r in csv.DictReader(file):
                if int(r["size"]) == size:
                    rows.append({"kind":r["kind"],"penalty":float(r["penalty"]),"boost":float(r["boost"]),
                                 "background":float(r["background"]), "source":folder,
                                 **{g:float(r[g]) for g in ("dev","hold","all")}})
    return max(rows,key=lambda r:r["all"])


def segment_logits(ctx, cfg):
    if cfg["source"] == "refinement":
        prior = penalties(ctx)[cfg["kind"]]
    else:
        prior = build_prior(ctx)[cfg["kind"]]
    scores = ctx.restored.clone()
    scores[1:] -= cfg["penalty"]*prior[:,None,None]
    scores += cfg["boost"]*ctx.box_boost
    scores[0] += cfg["background"]
    return scores


def bias_grid():
    return np.array([-1.5,-1.,-.6,-.3,0.,.3,.6,1.,1.5],dtype=np.float32)


def fit_bias(sweep, indices, penalty):
    stats = sweep[indices].sum(0)
    tp, fp, fn = np.moveaxis(stats,-1,0)
    grid=bias_grid()
    iou = tp/np.maximum(tp+fp+fn,1)
    support = (sweep[indices,:,4,0]+sweep[indices,:,4,2]>0).sum(0)
    preference = iou - np.abs(grid)[None,:]*(penalty+1e-8)
    bias = grid[preference.argmax(1)].copy()
    bias[support<5]=0
    bias[0]=0
    return bias


@torch.inference_mode()
def collect(size, cfg, selected):
    if selected is None:
        result = np.zeros((315,21,len(bias_grid()),3),dtype=np.int64)
        grid = torch.as_tensor(bias_grid(),device="cuda")
    else:
        result = np.zeros((315,len(selected),21,21),dtype=np.int64)
        offsets = torch.as_tensor(np.array(selected),device="cuda",dtype=torch.float32)
    for i, row in enumerate(cached_rows(size)):
        ctx = context(row)
        logits = segment_logits(ctx,cfg)
        truth = row["gt_mask"]
        if selected is not None:
            for j,bias in enumerate(offsets):
                pred = (logits+bias[:,None,None]).argmax(0).to(torch.uint8).cpu().numpy()
                result[i,j] = confusion(pred,truth)
            continue
        valid = torch.as_tensor(truth!=255,device="cuda")
        labels = torch.as_tensor(truth,device="cuda")[valid].long()
        scores = logits[:,valid]
        top,top_class = scores.topk(2,dim=0)
        margin = scores - top[0][None]
        margin.scatter_(0,top_class[:1],top[:1]-top[1:2])
        target = torch.arange(21,device="cuda")[:,None] == labels[None]
        # A class wins when bias beats the largest competing logit.
        n = torch.bucketize(-margin.contiguous(),grid,right=True)
        codes = ((torch.arange(21,device="cuda")[:,None]*2 + target.long())*(1+len(grid))+n)
        counts = torch.bincount(codes.flatten(),minlength=21*2*(1+len(grid))).reshape(21,2,-1).cpu().numpy()
        total_positive = counts[:,1,:].sum(1)
        appearances = counts.cumsum(2)[:,:,:-1]
        result[i,:,:,0] = appearances[:,1]
        result[i,:,:,1] = appearances[:,0]
        result[i,:,:,2] = total_positive[:,None]-appearances[:,1]
    return result


def main():
    setup()
    groups=validation_groups(val_ids())
    records=[]
    for size in (608,576,544,512,480):
        begin=time.monotonic()
        config=choose_segmentation(size)
        sweep=collect(size,config,None)
        np.save(CACHE/f"bias_sweep_{size}.npy",sweep)
        candidates = [{"fit":"none","penalty":None,"bias":[0.]*21}]
        for fit in ("dev","all"):
            for penalty in (.01,.003,.001,.0):
                candidates.append({"fit":fit,"penalty":penalty,
                                   "bias":fit_bias(sweep,groups[fit],penalty).tolist()})
        matrices = collect(size,config,[x["bias"] for x in candidates])
        np.save(CACHE/f"biased_matrices_{size}.npy",matrices)
        scores = {g:mask_scores(matrices[ix].sum(0))[0] for g,ix in groups.items()}
        assert abs(float(scores["all"][0])-config["all"])<1.e-7
        for j,candidate in enumerate(candidates):
            candidate.update({g:float(v[j]) for g,v in scores.items()})
            records.append({"size":size,"index":j,**candidate})
        print(size,round(time.monotonic()-begin,1),"s",
              [(r["fit"],round(r["all"],6),round(r["hold"],6)) for r in candidates],flush=True)
        save_json(CACHE/f"seg_final_{size}.json", {"config":config,"bias_options":candidates})
        save_csv(OUT/"segmentation_bias.csv",records)


if __name__=="__main__":
    main()
