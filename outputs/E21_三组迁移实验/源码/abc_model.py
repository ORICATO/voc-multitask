"""One shared backbone per deployed variant. No label, path or image ID enters the model."""
from pathlib import Path
import os,json,copy
import torch
from torch import nn
import numpy as np
from settings import ROOT,WORK,WEIGHT,read,write,digest,original_policy,plan
from checkpoint_id import SHA256
from predict_one import load_weights
from cache_raw import setup
from inference import preprocess,extract_batch,postprocess
from detect import SmallDetector,MultiTaskModel,build_backbone,MultiTaskHeads,MicroFCOS
from voc_kd_inputs.overall_rules import prepare,apply_cls,apply_seg
from plus import Enhanced,EdgeNet,RegionHead,PixelHead
from rmodel import ResponseModel,blocks
from proposals import micro_head
REF=Path(os.environ.get("REFERENCE_R",ROOT/"E27C-R.pth"))
REF_SHA="e69f2c2aa5f4d18045429c669fc6bcf1eddefc3512d975e2c2c3b4ca7eb07255"
FORMAT="E21-MultiTask-Transfer-v1"

def student(device):
    setup()
    return load_weights(WEIGHT,device).eval().requires_grad_(False)
def cloned(body,parts,meta):
    small=SmallDetector(body,MicroFCOS(body.heads.detection),meta["base"],meta["small"])
    plus=Enhanced(small,RegionHead(),EdgeNet(),PixelHead(),meta["plus"])
    return ResponseModel(plus,parts,meta["r"])

def transfer(device):
    # All E21 student tensors replace the E27 student. All 7 extensions remain E27-trained.
    if digest(REF)!=REF_SHA:raise ValueError("Reference bundle changed")
    raw=student("cpu")
    src=torch.load(REF,map_location="cpu",weights_only=True)
    assert src["format"]=="E27C-R-v1" and src["original"]==original_policy()
    meta=dict(base=src["original"],small=src["auxiliary"],plus=src["plus_selection"],r=src["selection"])
    net=cloned(raw,blocks(),meta)
    full=src['model']
    prefix="plus.original.student."
    old={k[len(prefix):]:v for k,v in full.items() if k.startswith(prefix)}
    assert len(old)==437 and old.keys()==raw.state_dict().keys()
    for k,v in raw.state_dict().items():
        assert old[k].shape==v.shape and old[k].dtype==v.dtype
        full[prefix+k]=v
    net.load_state_dict(full,strict=True)
    assert all(torch.equal(v,full[k]) for k,v in net.state_dict().items())
    return net.to(device).eval().requires_grad_(False)

def load_layer(model,name,epoch):
    state=torch.load(WORK/name/f"{name}_{epoch:02d}.pth",map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    return model

def make_small(device,spec=None):
    if spec is None:spec=read(ROOT/"S.json")
    raw=student(device)
    branch,ep=spec["small"]["source"].rsplit("_",1)
    head=micro_head(raw,WORK/branch/f"micro_{ep}.pth")
    return SmallDetector(raw,head,spec["base"],spec["small"]).eval().requires_grad_(False)

def make_plus(device,spec=None):
    if spec is None:spec=read(ROOT/"Plus.json")
    s=make_small(device,spec)
    e=spec['epochs']
    return Enhanced(s,load_layer(RegionHead(),"roi",e["roi"]),load_layer(EdgeNet(),"edge",e["edge"]),
                    load_layer(PixelHead(),"pixel",e["pixel"]),spec["plus"]).to(device).eval().requires_grad_(False)
def retrained(device,spec=None):
    if spec is None:spec=read(ROOT/"C.json")
    plus=make_plus(device,spec)
    modules={k:load_layer(m,k,spec['epochs'][k]) for k,m in blocks().items()}
    return ResponseModel(plus,modules,spec["r"]).to(device).eval().requires_grad_(False)

def unified(plan):
    p=copy.deepcopy(plan);p["classification"]["thresholds"]=[.55]*20
    return p

@torch.inference_mode()
def base_compare(raw,batch,policies,include_original=True):
    """Same E21 head outputs for J, the NMS-only control and all no-branch policies."""
    x,geo=zip(*batch,strict=True)
    from cache_study import one_batch
    from cache_raw import extract
    from inference import cam_logits,local_evidence
    dev=next(raw.parameters()).device
    features=raw.backbone(torch.stack(x).to(dev))
    outputs=raw.heads(features,geo)
    result={}
    if include_original:
        for name,t in [("J",.60),("NMS",.50)]:
            if isinstance(include_original,str) and name!=include_original:continue
            native=raw.heads.predict(outputs,geo,class_threshold=.5,score_threshold=.05,nms_iou=t)
            items=[]
            for item,logits,g in zip(native,outputs["segmentation"],geo,strict=True):
                ctx=prepare(item,logits,g)
                scores=item["scores"]*(.50+.50*(4*ctx.support).clamp(max=1).sqrt())
                joint={**item,"class_present":apply_cls(ctx,"box_and_mask"),"scores":scores,"mask":apply_seg(ctx,"image_and_box")}
                items.append({k:joint[k].cpu().numpy() for k in ("scores","labels","boxes","class_present","class_probabilities","mask")})
            result[name]=items
    if policies:
        cam=cam_logits(raw.heads.classification,features[-1])
        rows=[]
        for i,g in enumerate(geo):
            r=extract(outputs,i,g)
            r.update(local=local_evidence(raw.heads.classification,features[-1][i],g),class_map=cam[i])
            rows.append(r)
        for k,it in postprocess(rows,policies,{},dev).items():result[k]=it["joint"]
    return result

def parameters(net):
    def size(z):return sum(p.numel() for p in z.parameters())
    s=net.plus.original
    return dict(base=size(s.student),P2=size(s.aux),roi=size(net.plus.roi),edge=size(net.plus.edge),
                pixel=size(net.plus.pixel),**{k:size(m) for k,m in net.extra.items()},total=size(net))
