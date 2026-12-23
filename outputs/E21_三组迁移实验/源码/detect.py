"""A frozen student and an optional P2 branch."""
from pathlib import Path
import torch
from torch import nn
from settings import ROOT,read,digest
from checkpoint_id import SHA256
from cache_study import one_batch
from cache_raw import setup
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads
from micro import MicroFCOS
from inference import preprocess,postprocess
from proposals import proposals,micro_head
from scale_score import extend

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

