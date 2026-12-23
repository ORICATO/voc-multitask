"""Deployment for E27C-S+. No label input, no data-dependent fitting, one shared backbone call."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from settings import ROOT,NAMES,read,write,digest
from study import frozen,packed,base_net,S_SHA,CHECKPOINT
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

VERSION="E27C-Splus-1"
DEFAULT=ROOT/"E27C-Splus.pth"

def lock():
    file=ROOT/"增量参数"/"selection.json"
    if digest(file)!=(ROOT/"selection.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Selection file was modified")
    record=read(file)
    if record["baseline_sha256"]!=S_SHA:raise ValueError("Wrong baseline")
    return record

def load_extra(key,model,weights):
    w=weights[key]
    p=ROOT/"增量参数"/w["path"]
    if digest(p)!=w["sha256"]:raise ValueError("Checkpoint changed")
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return model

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

def from_delta(device=None):
    if device is None:device="cuda" if torch.cuda.is_available() else "cpu"
    record=lock()
    s=base_net(device)
    model=Enhanced(s,load_extra("roi",RegionHead(),record["weights"]),
                   load_extra("edge",EdgeNet(),record["weights"]),
                   load_extra("pixel",PixelHead(),record["weights"]),record)
    return model.to(device).eval().requires_grad_(False)

def bundle(dest):
    if dest.exists():raise FileExistsError(dest)
    net=from_delta("cpu")
    full=dict(version=VERSION,original=net.original.base,auxiliary=net.original.config,selection=net.selection,
              model=net.state_dict())
    pending=dest.with_suffix(".pending")
    torch.save(full,pending);pending.replace(dest)
    report=dict(sha256=digest(dest),parameters=sum(p.numel() for p in net.parameters()),
                by_module={k:sum(p.numel() for p in mod.parameters()) for k,mod in net.named_children()})
    write(dest.with_suffix(".sha256.json"),report)
    print(report,flush=True)

def load_plus(path=DEFAULT,device=None):
    setup()
    if device is None:device="cuda" if torch.cuda.is_available() else "cpu"
    path=Path(path);meta=path.with_suffix(".sha256.json")
    if meta.exists() and digest(path)!=read(meta)["sha256"]:raise ValueError("Invalid bundle digest")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state.get("version")!=VERSION or state["selection"]["baseline_sha256"]!=S_SHA:
        raise ValueError("Expected an E27C-Splus.pth checkpoint")
    student=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    s=SmallDetector(student,MicroFCOS(student.heads.detection),state["original"],state["auxiliary"])
    net=Enhanced(s,RegionHead(),EdgeNet(),PixelHead(),state["selection"])
    net.load_state_dict(state["model"],strict=True)
    return net.to(device).eval().requires_grad_(False)

def save_one(net,path,dest,key):
    observed=[]
    hook=net.original.student.backbone.register_forward_hook(lambda m,x,y:observed.append(len(x[0])))
    try:out=net.predict(path,key)
    finally:hook.remove()
    assert observed==[1]
    dets=[dict(label=NAMES[int(l)-1],score=float(s),xyxy=b) for l,s,b in zip(out["labels"],out["scores"],out["boxes"],strict=True)]
    dest.mkdir(parents=True,exist_ok=False)
    Image.fromarray(out["mask"]).save(dest/"mask.png")
    write(dest/"prediction.json",dict(recipe=key,backbone_passes=1,coordinate_system="original image continuous XYXY",
          class_names=NAMES,class_scores=out["class_probabilities"],thresholds=net.original.base["classification"]["thresholds"],
          labels=[c for c,k in zip(NAMES,out["class_present"]) if k],detections=dets))
    print("Backbone passes",len(observed),"detections",len(dets),"output",dest,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path)
    p.add_argument("--delta",action="store_true")
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=("cpu","cuda"))
    p.add_argument("--recipe",default="S+",choices=("S","S+","Loc","Balance","Lite","BoxOnly","MaskOnly","RankOnly","GeometryOnly","GuideOnly"))
    p.add_argument("--image",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.pack:bundle(a.pack)
    else:
        if not a.image or not a.output or a.output.exists():p.error("Provide --image and a new --output folder")
        net=from_delta(a.device) if a.delta else load_plus(a.full,a.device)
        save_one(net,a.image,a.output,a.recipe)

