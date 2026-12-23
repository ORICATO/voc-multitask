"""Bounded class evidence from a second semantic decoder plus guided filtering."""
import torch
import torch.nn.functional as F
from semantics import Maps
from voc_kd_inputs.overall_rules import _restored

def rgb_input(batch_item):
    x,g=batch_item
    left,top=g.pad_xy
    h,w=g.resized_size
    return (x[:,top:top+h,left:left+w]*x.new_tensor([.229,.224,.225])[:,None,None]+x.new_tensor([.485,.456,.406])[:,None,None]).clamp(0,1)

def compose(z,delta,amount,bg,gating,confidence):
    a=amount
    if gating=="confident":
        a=amount*(.35+.65*confidence[:,None,None])
    elif gating=="uncertain":
        a=amount*(1.15-.6*confidence[:,None,None])
    elif gating=="concordant":
        a=amount*torch.where((delta<0)&(z[1:]>z[:1]),.5,1.)
    elif gating!="plain":raise ValueError(gating)
    out=z.clone()
    out[1:]+=a*delta
    out[0]+=amount*bg
    return out

def guidance(d,z,rgb,opts):
    maps=Maps(d,z,rgb)
    corrected=z.clone()
    for key,weight in opts.items():
        corrected[1:].add_(maps.feature(key),alpha=weight)
    return corrected

def mask_fusion(d,high,z,batch_item,spec,return_logits=False):
    if spec["name"]=="S":return d["mask"]
    rgb=rgb_input(batch_item).to(z.device)
    core=guidance(d,z,rgb,spec["maps"])
    if spec["amount"]>0:
        aux=_restored(high,batch_item[1])
        cap=spec["cap"]
        delta=((aux[1:]-aux[:1])/cap).tanh()*cap
        conf=torch.as_tensor(d["class_probabilities"],dtype=z.dtype,device=z.device)
        core=compose(core,delta,spec["amount"],spec["bg"],spec["gating"],conf)
    if return_logits:return core
    return core.argmax(0).to(torch.uint8).cpu().numpy()

