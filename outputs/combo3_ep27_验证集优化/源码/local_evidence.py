"""Use the existing image classifier on local C5 patches in the same forward pass."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from cache_raw import setup
from evaluation import CACHE, DATA, WEIGHT
from run_combo3 import load_model
from voc_kd_inputs.data import VOCMultiTask, split_ids


@torch.inference_mode()
def local_evidence(head, c5, geo):
    channels, h, w = c5.shape
    left, top = geo.pad_xy
    rh, rw = geo.resized_size
    sides = geo.canvas_size
    y = (torch.arange(h,device=c5.device)+.5)*sides[0]/h
    x = (torch.arange(w,device=c5.device)+.5)*sides[1]/w
    valid = ((y[:,None] >= top)&(y[:,None]<top+rh)&(x[None,:]>=left)&(x[None,:]<left+rw))
    projection = head.classifier(c5.permute(1,2,0).float())
    values = projection[valid].T
    best = values.max(1).values
    n = values.shape[1]
    top = values.topk(min(n,8)).values
    out = {"peak":best,"best4":top[:,:4].mean(1),"best8":top.mean(1)}
    for window in (3,5):
        pooled = F.avg_pool2d((projection*valid[:,:,None]).permute(2,0,1),window,1,window//2)
        amount = F.avg_pool2d(valid[None].float(),window,1,window//2)
        best_grid = (pooled/amount.clamp_min(.65)).flatten(1).amax(1)
        out[f"window{window}"] = best_grid
    return {key:value.cpu().numpy() for key,value in out.items()}


@torch.inference_mode()
def collect(model, ids, size):
    data = VOCMultiTask(str(DATA),ids,train=False,canvas=size)
    samples = []
    start = time.monotonic()
    for index in range(0,len(ids),4):
        block = [data[i] for i in range(index,min(index+4,len(data)))]
        feats = model.backbone(torch.stack([x["image"] for x in block]).cuda())
        head = model.heads.classification
        samples += [local_evidence(head,feat,r["geometry"]) for feat,r in zip(feats[-1],block,strict=True)]
    np.savez(CACHE/f"local_{size}.npz",**{k:np.stack([item[k] for item in samples]) for k in samples[0]})
    print("C5 evidence",size,len(ids),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    setup()
    model,_=load_model(WEIGHT,torch.device("cuda"))
    val = split_ids(DATA)[1]
    for size in (512,608,576,544,480):
        collect(model,val,size)
