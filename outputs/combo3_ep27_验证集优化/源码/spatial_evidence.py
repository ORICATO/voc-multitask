"""Screen a weak, spatially varying class-activation prior using the existing C5 classifier."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from cache_raw import setup, geo_from
from class_policy import routed_score
from evaluation import CACHE, DATA, OUT, WEIGHT, mask_scores, save_csv, validation_groups
from fusion import cached_rows, class_features, decode, val_ids
from logit_calibration import segment_logits
from run_combo3 import load_model
from segment_screen import context
from voc_kd_inputs.data import VOCMultiTask


def cam_logits(head, features):
    return head.classifier(features.permute(0,2,3,1).float()).permute(0,3,1,2).contiguous()


def spatial_map(cam, geo):
    left, top = geo.pad_xy
    h,w = geo.resized_size
    resized = F.interpolate(cam[None], size=geo.canvas_size, mode="bilinear", align_corners=False)
    restored = F.interpolate(resized[:,:,top:top+h,left:left+w],size=geo.original_size,
                            mode="bilinear",align_corners=False)[0]
    return (restored/20.).tanh()


def change_logits(scores, spatial, confidence, thresholds, spec):
    weight, presence, bg = spec
    out = scores.clone()
    if weight:
        out[1:] += weight * spatial
    if presence:
        margin = torch.as_tensor(np.asarray(confidence)-np.asarray(thresholds),device=out.device,dtype=out.dtype)
        out[1:] += presence*(margin/.20).tanh()[:,None,None]
    out[0] += bg
    return out


@torch.inference_mode()
def trial(model, size, extended=False):
    plans=json.loads((OUT/"validation_candidates.json").read_text(encoding="utf-8"))
    plan=plans[f"all_{size}"]
    modes=("shared","all")
    spec=[(0.,0.,0.)]
    for w in (-.6,.6,1.2,2.4):
        for boost in (0.,.75):
            for bg in (-.5,0.,.5):
                spec.append((w,boost,bg))
    for presence in (.5,1.25,2.5):
        for bg in (-.5,0.,.75):
            spec.append((0.,presence,bg))
    if extended:
        spec = [(0.,0.,0.)]
        for weight in (-.6,-1.2,-2.,-3.):
            for presence in (0.,.75,1.5):
                for bg in (-1.25,-.6,0.,.4):
                    spec.append((weight,presence,bg))
    ids=val_ids()
    ds=VOCMultiTask(str(DATA),ids,train=False,canvas=size)
    groups=validation_groups(ids)
    with np.load(CACHE/f"local_{size}.npz") as f:
        local=dict(f)
    matrices=np.empty((2,315,len(spec),21,21),dtype=np.int64)
    start=time.monotonic()
    for i, row in enumerate(cached_rows(size)):
        if i%4==0:
            batch = torch.stack([ds[j]["image"] for j in range(i,min(len(ds),i+4))]).cuda()
            maps = cam_logits(model.heads.classification,model.backbone(batch)[-1])
        spatial=spatial_map(maps[i%4],geo_from(row))
        ctx=context(row)
        info=class_features(row,decode(row))
        base=segment_logits(ctx,plan["segmentation"])
        labels=torch.as_tensor(row["gt_mask"],device="cuda",dtype=torch.int32).flatten()
        valid=torch.where(labels!=255)[0]
        codes=21*labels[valid]
        for m,mode in enumerate(modes):
            config=plans[f"{mode}_{size}"]
            rule=config["classification"]
            prop=routed_score(info,{k:v[i] for k,v in local.items()},rule)
            bias=torch.as_tensor(config["segmentation"]["bias"],device="cuda",dtype=base.dtype)
            adjusted=base+bias[:,None,None]
            for j in range(0,len(spec),8):
                subset=spec[j:j+8]
                preds=[change_logits(adjusted,spatial,prop,rule["thresholds"],s).argmax(0).flatten()[valid].int()
                       for s in subset]
                off=torch.arange(len(subset),device="cuda",dtype=torch.int32)[:,None]*441
                indices=(torch.stack(preds)+codes[None]+off).flatten()
                matrices[m,i,j:j+len(subset)]=np.bincount(indices.cpu().numpy(),minlength=len(subset)*441).reshape(-1,21,21)
    rows=[]
    for m,mode in enumerate(modes):
        results={g:mask_scores(matrices[m,ix].sum(0))[0] for g,ix in groups.items()}
        for j,s in enumerate(spec):
            rows.append({"recipe":f"{mode}_{size}","cam":s[0],"presence":s[1],"background":s[2],
                         **{g:float(val[j]) for g,val in results.items()}})
        print(mode,size,"baseline",round(results["all"][0],6),"best",
              max((r for r in rows if r["recipe"]==f"{mode}_{size}"),key=lambda r:r["all"]),flush=True)
    tag="refit" if extended else "search"
    np.save(CACHE/f"spatial_{tag}_{size}.npy",matrices)
    print("seconds",round(time.monotonic()-start,1),flush=True)
    return rows


if __name__=="__main__":
    setup()
    parser=argparse.ArgumentParser()
    parser.add_argument("--extended",action="store_true")
    args=parser.parse_args()
    model,_=load_model(WEIGHT,torch.device("cuda"))
    rows=[]
    for size in (576,544,608,512,480):
        rows.extend(trial(model,size,args.extended))
        target = "spatial_refit.csv" if args.extended else "spatial_evidence.csv"
        save_csv(OUT/target,rows)
