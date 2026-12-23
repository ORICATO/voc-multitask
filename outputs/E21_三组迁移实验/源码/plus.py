"""Region and semantic refinements on one shared backbone pass."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from settings import ROOT,NAMES,read,write,digest
from study import frozen,packed
from cache_raw import setup
from inference import preprocess
from detect import SmallDetector,MultiTaskModel,build_backbone,MultiTaskHeads,MicroFCOS
from edges import EdgeNet,predict_box
from edge_input import selected
from roi import RegionHead,region_predictions
from regions import candidates
from dual import dual
from consensus import field,apply_field
from pixel import PixelHead
from mask_mix import mask_fusion

VERSION="E21-Plus"
class Enhanced(nn.Module):
    def __init__(self,original,rnet,enet,pnet,selection):
        super().__init__()
        self.original=original
        self.roi=rnet
        self.edge=enet
        self.pixel=pnet
        self.selection=selection

    @torch.inference_mode()
    def compare(self,batch,keys,compact=True,collect=False):
        # All policies share the same frozen S outputs, without feedback into classification or P2.
        if len(set(keys))!=len(keys) or not keys:raise ValueError("Expected distinct recipe names")
        plans=[self.selection["plans"][k] for k in keys]
        if collect and list(keys)!=["S+"]:raise ValueError("Intermediate data are only exposed for S+")
        use_roi=any(p["det"] is not None for p in plans)
        use_edge=any(p["det"] and p["det"]["edge"] for p in plans)
        use_pixel=any(p["seg"]["name"]=="fusion" for p in plans)
        base,raw,feats=frozen(self.original,batch)
        high=self.pixel(feats)[0] if use_pixel else None
        ds=[packed(d,r,True) for d,r in zip(base,raw,strict=True)]
        if use_roi:
            # Locked policies never add/relabel boxes or vote across extra pre-NMS candidates.
            # The ROI and patch networks normalize each region separately.
            compact=compact and all(not p["det"] or (not p["det"]["update"].get("vote",0.)
                    and p["det"]["update"]["rule"] in ("semantic","iou")) for p in plans)
            if compact:
                proposals=[]
                for d in ds:
                    sel=selected(d)
                    proposals.append(dict(index=sel,boxes=d["boxes"][sel],scores=d["scores"][sel],labels=d["labels"][sel]))
            else:
                proposals=[candidates(d) for d in ds]
            inputs=[dict(boxes=c["boxes"],shape=d["shape"],index=np.arange(len(c["boxes"]))) for c,d in zip(proposals,ds)]
            pred=region_predictions(self.roi,feats,inputs,[g for _,g in batch])
        out={k:[] for k in keys}
        for i,(ref,d) in enumerate(zip(base,ds,strict=True)):
            e=predict_box(self.edge,d) if use_edge else None
            masks={"S":ref["mask"]};cache={}
            for key,recipe in zip(keys,plans):
                cfg=recipe["det"];mask_spec=recipe["seg"]
                item={k:ref[k] for k in ("boxes","labels","scores","class_probabilities","class_present")}
                if cfg:
                    token=json.dumps(cfg,sort_keys=True)
                    if token not in cache:
                        if cfg["edge"]:
                            cache[token]=dual(d,pred[i],proposals[i],e,cfg)
                        else:
                            cache[token]=apply_field(d,field(d,pred[i],proposals[i]),**cfg["update"])
                    item.update(cache[token])
                k=mask_spec["name"]
                if k not in masks:
                    pred_mask=mask_fusion(d,high[i] if high is not None else None,ref["refined"],batch[i],mask_spec,return_logits=collect)
                    if collect:
                        item["z"]=pred_mask
                        item["scores_in"]=d["scores"]
                        item["priors"]=d["image"]
                        item["local"]=raw[i]["local"]["peak"]
                        pred_mask=pred_mask.argmax(0).byte().cpu().numpy()
                    masks[k]=pred_mask
                item["mask"]=masks[k]
                out[key].append(item)
        if collect:return out["S+"],feats,raw
        return out

    def forward(self,batch,recipe="S+"):
        return self.compare(batch,[recipe])[recipe]

    def predict(self,image,recipe="S+"):
        return self([preprocess(Path(image),512)],recipe)[0]

