"""One-pass E27-C small-object extension. Supports a full .pth or original E27 plus a delta."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from settings import ROOT,WEIGHT,plan,read,write,digest,NAMES
from checkpoint_id import SHA256
from predict_one import load_weights
from cache_study import one_batch
from cache_raw import setup
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads
from micro import MicroFCOS
from inference import preprocess,postprocess
from proposals import proposals,micro_head
from scale_score import extend

FORMAT="E27C-P2-FCOS-v1"
DEFAULT=ROOT/"E27C-S.pth"

def params(root=ROOT):
    folder=root/"模型参数"
    if digest(folder/"locked.json")!=(root/"frozen.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Frozen configuration checksum mismatch")
    lock=read(folder/"locked.json")
    if SHA256!=lock["epoch27"] or digest(root/"C.json")!=lock["config"]:
        raise ValueError("Unexpected baseline")
    return lock

class SmallDetector(nn.Module):
    def __init__(self,student,aux,base,config):
        super().__init__()
        self.student=student
        self.aux=aux
        self.base=base
        self.config=config

    @torch.inference_mode()
    def forward(self,batch,return_base=False):
        device=next(self.student.parameters()).device
        features,geos,raw=one_batch(self.student,batch)
        c=postprocess(raw,{"C":self.base},{},device)["C"]["joint"]
        if self.aux is None:
            return (c,c) if return_base else c
        aux=proposals(self.aux(features),geos)
        output=[]
        for d,r,a in zip(c,raw,aux,strict=True):
            ref={**d,"confidence":d["class_probabilities"],"mask":r["mask"],"p":r["p"],"shape":r["shape"]}
            change=extend(ref,a,r,self.config["method"],self.config["ranking"],self.config["params"])
            output.append({**d,**change})
        return (output,c) if return_base else output

    def predict(self,image):
        return self([preprocess(Path(image),512)])[0]

def from_original(checkpoint,recipe="S",device="cuda"):
    setup()
    lock=params()
    model=load_weights(Path(checkpoint),torch.device(device))
    aux=None;spec=None
    if recipe!="C":
        spec=lock["plans"][recipe]
        source=spec["source"]
        head_path=ROOT/"模型参数"/(source+".pth")
        if digest(head_path)!=lock["weights"][source]:
            raise ValueError("P2 checkpoint mismatch")
        aux=micro_head(model,head_path)
    return SmallDetector(model,aux,plan(),spec).eval().requires_grad_(False)

def bundle(checkpoint,out=DEFAULT):
    net=from_original(checkpoint,"S","cpu")
    frozen={"format":FORMAT,"recipe":"S","base_hash":SHA256,"base_config":net.base,
            "small_config":net.config,"model":net.state_dict()}
    temp=out.with_suffix(".pending")
    torch.save(frozen,temp);temp.replace(out)
    write(out.with_suffix(".sha256.json"),dict(sha256=digest(out),parameters=sum(p.numel() for p in net.parameters())))
    print("Bundled",out,digest(out),flush=True)

def load_detector(path=DEFAULT,device=None):
    """Use once at program startup. Call net.predict(path) per image or net(batch) with preprocessed images."""
    setup();path=Path(path)
    if device is None:device="cuda" if torch.cuda.is_available() else "cpu"
    sidecar=path.with_suffix(".sha256.json")
    if sidecar.exists() and digest(path)!=read(sidecar)["sha256"]:
        raise ValueError("Combined checkpoint digest mismatch")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state.get("format")!=FORMAT or state.get("base_hash")!=SHA256:
        raise ValueError("Expected a complete E27C-S.pth. For original E27 use --checkpoint.")
    student=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    net=SmallDetector(student,MicroFCOS(student.heads.detection),state["base_config"],state["small_config"])
    net.load_state_dict(state["model"],strict=True)
    return net.to(device).eval().requires_grad_(False)

def save_one(net,path,dest,recipe):
    calls=[]
    hook=net.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
    try:out=net.predict(path)
    finally:hook.remove()
    assert calls==[1]
    dets=[dict(label=NAMES[int(l)-1],score=float(s),xyxy=b) for l,s,b in zip(out["labels"],out["scores"],out["boxes"],strict=True)]
    dest.mkdir(parents=True,exist_ok=False)
    Image.fromarray(out["mask"]).save(dest/"mask.png")
    write(dest/"prediction.json",dict(recipe=recipe,backbone_passes=1,coordinate_system="original image, continuous XYXY",
          class_names=NAMES,class_scores=out["class_probabilities"],thresholds=net.base["classification"]["thresholds"],
          labels=[c for c,k in zip(NAMES,out["class_present"]) if k],detections=dets))
    print("Backbone passes",len(calls),"detections",len(dets),"output",dest,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--full",type=Path,help="Combined E27C-S.pth")
    source.add_argument("--checkpoint",type=Path,help="Original E27 weights or delivery ZIP, with small head under 模型参数")
    parser.add_argument("--recipe",choices=("S","L","T","P2","C"),default="S")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu",choices=("cuda","cpu"))
    parser.add_argument("--image",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if args.full and args.recipe!="S":
        parser.error("The full deployment model contains only the S recipe")
    if args.output.exists():parser.error("Choose an unused output path")
    if args.checkpoint or args.recipe!="S" or not (args.full or DEFAULT).exists():
        model=from_original(args.checkpoint or WEIGHT,args.recipe,args.device)
    else:
        model=load_detector(args.full or DEFAULT,args.device)
    save_one(model,args.image,args.output,args.recipe)
if __name__=="__main__":main()

