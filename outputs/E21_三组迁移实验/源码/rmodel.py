"""Distance, context and conditional mask branches sharing one backbone pass."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from settings import ROOT,NAMES,read,write,digest
from plus import Enhanced,EdgeNet,RegionHead,PixelHead,VERSION as VERSION_PLUS
from detect import SmallDetector,MultiTaskModel,build_backbone,MultiTaskHeads,MicroFCOS
from cache_raw import setup
from inference import preprocess
from rstudy import SHA,frozen_plus
from dense import DistributionHead,decode
from prototype import ContextHead
from focus import FocusHead,focus_predict,render
from reconcile import reduce_dense
from transfer import context,merge
from contour import context_vote,corrected,map_bank
from context_policy import logits
def blocks():
    return dict(dense=DistributionHead(),context=ContextHead(),focus=FocusHead())
    
class ResponseModel(nn.Module):
    def __init__(self,plus,parts,meta):
        super().__init__()
        self.plus=plus
        self.extra=nn.ModuleDict(parts)
        self.spec=meta

    @torch.inference_mode()
    def compare(self,batch,keys,*,compact=True):
        if not keys or len(set(keys))!=len(keys):raise ValueError("Distinct policy keys required")
        configs=[self.spec["recipes"][k] for k in keys]
        use_local=any(c["mask"] and c["mask"]["weight"] for c in configs)
        use_ctx=any(c["mask"] and (c["mask"]["vote"] or c["mask"]["kind"] not in ("raw","protected","positive","selective","independent","interior")) for c in configs)
        use_det=any(c["det"] for c in configs)
        use_dense=use_local or use_det
        simple_mask=all(not c["mask"] or c["mask"]["kind"]=="raw" for c in configs)
        basic_rank=all(not c["det"] or c["det"]["rank"] not in ("fg","class") for c in configs)
        if not use_dense and not use_ctx:return {k:self.plus(batch,"S+") for k in keys}
        frozen,feats,_=self.plus.compare(batch,["S+"],collect=True)
        geos=[g for x,g in batch]
        for r,g in zip(frozen,geos,strict=True):r["shape"]=g.original_size
        if use_dense:preds=[reduce_dense(d) for d in decode(self.extra["dense"](feats),geos)]
        if use_ctx:fine=self.extra["context"](feats,fine_only=True) if compact else self.extra["context"](feats)[0]
        if use_local:rois=focus_predict(self.extra["focus"],feats,frozen,preds,geos,resident=compact)
        result={k:[] for k in keys}
        for i,(r,geo) in enumerate(zip(frozen,geos,strict=True)):
            dets={};masks={}
            if use_det:evidence=context(r,preds[i],compact=compact and basic_rank)
            alt=logits({"fine":fine[i]},geo) if use_ctx else None
            vote=context_vote(alt,r) if use_ctx else None
            if use_local:
                roi=render(rois[i],r["z"],positive_only=compact and simple_mask)
                basis={"raw":roi[0]}
                if not simple_mask:
                    basis=map_bank(r["z"],roi,alt if use_ctx else r["z"])
            for name,cfg in zip(keys,configs,strict=True):
                item={k:r[k] for k in ("boxes","scores","labels","class_present","class_probabilities","mask")}
                if cfg["det"]:
                    key=json.dumps(cfg["det"],sort_keys=True)
                    if key not in dets:dets[key]=merge(r,preds[i],evidence,**cfg["det"])
                    item.update(dets[key])
                if cfg["mask"]:
                    m=cfg["mask"]
                    key=json.dumps(m,sort_keys=True)
                    if key not in masks:
                        cue=basis[m["kind"]] if m["weight"] else None
                        updated=corrected(r["z"],cue,vote,m)
                        masks[key]=updated.argmax(0).to(torch.uint8).cpu().numpy()
                    item["mask"]=masks[key]
                result[name].append(item)
        return result

    def forward(self,batch,recipe="R"):
        return self.compare(batch,[recipe])[recipe]

    def predict(self,image,recipe="R"):
        return self([preprocess(Path(image),512)],recipe)[0]

