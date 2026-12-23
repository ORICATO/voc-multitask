"""E27C-R. The original, distribution, context and conditional mask heads share a single backbone pass."""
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
FORMAT="E27C-R-v1"
DEFAULT=ROOT/"E27C-R.pth"
def lock():
    f=ROOT/"增量"/"selection.json"
    if digest(f)!=(ROOT/"selection.sha256").read_text(encoding="ascii").strip():raise ValueError("Selection changed")
    meta=read(f)
    if meta["baseline"]!=SHA or meta["primary"]!="R":raise ValueError("Unexpected baseline")
    return meta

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

def from_delta(device=None):
    if device is None:device="cuda" if torch.cuda.is_available() else "cpu"
    plus=frozen_plus(device)
    meta=lock()
    parts=blocks()
    for key,layer in parts.items():
        rec=meta["weights"][key]
        path=ROOT/"增量"/rec["path"]
        if digest(path)!=rec["sha256"]:raise ValueError("Incorrect delta weight")
        layer.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
    return ResponseModel(plus,parts,meta).to(device).eval().requires_grad_(False)

def bundle(dest):
    if dest.exists():raise FileExistsError(dest)
    net=from_delta("cpu")
    current=net.plus
    meta=dict(format=FORMAT,original=current.original.base,auxiliary=current.original.config,
              plus_selection=current.selection,selection=net.spec,model=net.state_dict())
    pending=dest.with_suffix(".pending")
    torch.save(meta,pending);pending.replace(dest)
    report=dict(sha256=digest(dest),parameters=sum(p.numel() for p in net.parameters()),
                by_module={k:sum(p.numel() for p in v.parameters()) for k,v in {"S+":net.plus,**net.extra}.items()})
    write(dest.with_suffix(".sha256.json"),report)
    print(report,flush=True)

def load_r(path=DEFAULT,device=None):
    setup()
    if device is None:device="cuda" if torch.cuda.is_available() else "cpu"
    path=Path(path);meta=path.with_suffix(".sha256.json")
    if meta.exists() and digest(path)!=read(meta)["sha256"]:raise ValueError("Full checkpoint checksum mismatch")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state.get("format")!=FORMAT or state["selection"]["baseline"]!=SHA:
        raise ValueError("Expected E27C-R.pth")
    raw=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    s=SmallDetector(raw,MicroFCOS(raw.heads.detection),state["original"],state["auxiliary"])
    plus=Enhanced(s,RegionHead(),EdgeNet(),PixelHead(),state["plus_selection"])
    net=ResponseModel(plus,blocks(),state["selection"])
    net.load_state_dict(state["model"],strict=True)
    return net.to(device).eval().requires_grad_(False)

def save_one(net,path,dest,recipe):
    calls=[]
    hook=net.plus.original.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
    try:out=net.predict(path,recipe)
    finally:hook.remove()
    assert calls==[1]
    dets=[dict(label=NAMES[int(l)-1],score=float(s),xyxy=b) for l,s,b in zip(out["labels"],out["scores"],out["boxes"],strict=True)]
    dest.mkdir(parents=True,exist_ok=False)
    Image.fromarray(out["mask"]).save(dest/"mask.png")
    write(dest/"prediction.json",dict(recipe=recipe,backbone_passes=1,coordinate_system="original image continuous XYXY",
          class_names=NAMES,class_scores=out["class_probabilities"],thresholds=net.plus.original.base["classification"]["thresholds"],
          labels=[c for c,k in zip(NAMES,out["class_present"]) if k],detections=dets))
    print("Backbone passes",len(calls),"detections",len(dets),"output",dest,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path)
    p.add_argument("--delta",action="store_true")
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=("cpu","cuda"))
    p.add_argument("--recipe",default="R")
    p.add_argument("--image",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.pack:bundle(a.pack)
    else:
        if not a.image or not a.output or a.output.exists():p.error("Provide --image and a new --output folder")
        net=from_delta(a.device) if a.delta else load_r(a.full,a.device)
        if a.recipe not in net.spec["recipes"]:p.error("Unknown recipe")
        save_one(net,a.image,a.output,a.recipe)
if __name__=="__main__":main()

