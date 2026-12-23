"""Cache predictions without reading the matching labels. Optional heads share one backbone call."""
import hashlib
import numpy as np
import torch
from cache_raw import extract
from inference import cam_logits,local_evidence

def hashed(record,keys):
    h=hashlib.sha256()
    for key in keys:
        d=np.ascontiguousarray(record[key])
        h.update(str((d.dtype,d.shape)).encode());h.update(d.tobytes())
    return h.hexdigest()

def one_batch(model,batch):
    x,geos=zip(*batch,strict=True)
    device=next(model.parameters()).device
    features=model.backbone(torch.stack(x).to(device))
    outputs=model.heads(features,geos)
    maps=cam_logits(model.heads.classification,features[-1])
    raw=[]
    for i,geo in enumerate(geos):
        r=extract(outputs,i,geo)
        r["local"]=local_evidence(model.heads.classification,features[-1][i],geo)
        r["class_map"]=maps[i]
        raw.append(r)
    return features,geos,raw

