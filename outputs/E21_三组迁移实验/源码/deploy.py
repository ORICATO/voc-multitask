"""Deployment from one ABC file, or the compact extension file plus the initial E21."""
import argparse,os,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from abc_model import FORMAT,student,setup,blocks,cloned,MultiTaskModel,build_backbone,MultiTaskHeads
from abc_model import base_compare,preprocess,postprocess,extract_batch,unified
from settings import ROOT,read,write,digest,NAMES,WEIGHT
from checkpoint_id import SHA256

DEFAULT=ROOT/"E21-ABC.pth"
DELTA=ROOT/"E21-ABC-增量.pth"
PREFIX="plus.original.student."
def state_hash(d):
    h=hashlib.sha256()
    for k,t in sorted(d.items()):
        h.update(str((k,t.dtype,tuple(t.shape))).encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def unpack(file,device="cpu"):
    file=Path(file)
    meta=read(file.with_suffix(".sha256.json"))
    if digest(file)!=meta["sha256"]:raise ValueError("Bundle digest mismatch")
    state=torch.load(file,map_location="cpu",weights_only=True)
    if state["format"]!=FORMAT or state["student_sha256"]!=SHA256:raise ValueError("Unexpected E21 bundle")
    if not state["student"]:
        state["student"]=student("cpu").state_dict()
    assert state_hash(state["student"])==meta["body_digest"]
    return state

def build(state,group,device):
    raw=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    raw.load_state_dict(state["student"],strict=True)
    if group in ("A","A_shared","C0","C0_shared","J","NMS"):
        return raw.to(device).eval().requires_grad_(False)
    spec=state["plans"][group]
    net=cloned(raw,blocks(),spec)
    mapping={PREFIX+k:v for k,v in state["student"].items()}
    assert len(mapping)==437
    assert not set(mapping).intersection(state["extensions"][group])
    mapping.update(state["extensions"][group])
    net.load_state_dict(mapping,strict=True)
    return net.to(device).eval().requires_grad_(False)
class Experiment(nn.Module):
    def __init__(self,state,variant,device):
        super().__init__()
        self.variant=variant
        group=variant.split("_")[0] if variant.startswith(("B_","C_")) else variant
        self.group=group
        self.model=build(state,group,device)
        self.policy=None
        if group in ("A","C0","A_shared","C0_shared"):
            self.policy=state["plans"]["B" if group.startswith("A") else "C"]["base"]
            if group.endswith("_shared"):self.policy=unified(self.policy)
        if group in ("B","C","F"):self.policy=self.model.plus.original.base
    @property
    def student(self):
        return self.model.plus.original.student if self.group in ("B","C","F") else self.model
    @torch.inference_mode()
    def forward(self,batch):
        if self.group in ("J","NMS"):return base_compare(self.model,batch,{},self.group)[self.group]
        if self.group in ("A","C0","A_shared","C0_shared"):
            return base_compare(self.model,batch,{self.group:self.policy},False)[self.group]
        if self.variant.endswith("_S"):return self.model.plus.original(batch)
        if self.variant.endswith("_Plus"):return self.model.plus(batch,"S+")
        return self.model(batch,"R")
    def predict(self,image):
        return self([preprocess(Path(image),512)])[0]

OPTIONS=["J","NMS","A_shared","A","B_S","B_Plus","B","C0_shared","C0","C_S","C_Plus","C","F"]
def load_abc(variant="C",file=DEFAULT,device=None):
    if variant not in OPTIONS:raise ValueError(variant)
    if not device:device="cuda" if torch.cuda.is_available() else "cpu"
    setup()
    return Experiment(unpack(file),variant,device).eval().requires_grad_(False)

def save_one(model,image,folder):
    seen=[]
    hook=model.student.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
    try:out=model.predict(image)
    finally:hook.remove()
    assert seen==[1]
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    Image.fromarray(out["mask"]).save(folder/"mask.png")
    result=dict(variant=model.variant,backbone_passes=1,classes=NAMES,probabilities=out["class_probabilities"],
       active=[c for c,v in zip(NAMES,out["class_present"]) if v],
       thresholds=model.policy["classification"]["thresholds"] if model.policy else None,
       coordinate_system="continuous XYXY, original image",
       detections=[dict(category=NAMES[int(l)-1],confidence=float(s),xyxy=b) for l,s,b in zip(out["labels"],out["scores"],out["boxes"],strict=True)])
    write(folder/"prediction.json",result)
    print(model.variant,"One backbone pass",len(result["detections"]),"detections",folder)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--variant",choices=OPTIONS,default="C")
    p.add_argument("--weights",type=Path,default=DEFAULT)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"))
    a=p.parse_args()
    save_one(load_abc(a.variant,a.weights,a.device),a.image,a.output)
