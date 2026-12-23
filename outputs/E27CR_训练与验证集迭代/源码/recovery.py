"""Spatially restricted evidence for foreground/background disagreements, shared by every class."""
import torch
import numpy as np
from settings import area512

def confidence(dense,aux,d,z,shape):
    det=np.zeros(20)
    np.maximum.at(det,dense["labels"]-1,dense["scores"])
    p=d["class_probabilities"].clip(0,1)
    gap=(np.sqrt(det*aux[0].clip(0,1))-p).clip(0,1)
    diff=(np.sqrt(det*aux[2].clip(0,1))-p).clip(0,1)
    h,w=map(int,shape)
    gate=torch.zeros((20,h,w),device=z.device)
    use=(area512(dense["boxes"],shape)>32**2)&(dense['scores']>.08)
    for box,label,score in zip(dense["boxes"][use],dense["labels"][use],dense["scores"][use],strict=True):
        x,y,r,b=box
        cx=.06*(r-x);cy=.06*(b-y)
        u=gate[label-1,max(0,int(y-cy)):min(h,int(b+cy+1)),max(0,int(x-cx)):min(w,int(r+cx+1))]
        u.clamp_min_(float(score))
    def t(v):return torch.as_tensor(v,dtype=z.dtype,device=z.device)[:,None,None]
    return dict(gap=t(gap),diff=t(diff),det=t(det),primary=t(p),local=gate,context=t(aux[0]),strong=t(np.minimum(1,det+p)))

def cues(z,new,e):
    vote=(new/2).softmax(0)
    major=new.amax(0)
    # Clip only the change in foreground logit, keep the S+ map as the anchor.
    pos=(new[1:]-new[:1]).clip(-7,7)
    high=((new[1:]-major+5.)/5.).clip(0,1)
    local=(e["local"]*2.).clip(0,1)
    weight=(.35+.65*e["primary"])
    v=vote[1:]-vote[:1]
    pool=(vote[1:]*weight)
    return dict(standard=5*v*weight,positive=vote[1:]*6,soft=pos,calm=pos.clamp(-2,6),
                spatial=high*local,consensus=high*e["gap"],alt=high*e["diff"],
                recall=high*e["context"]*local,weak=high*e["context"]*(1.-e["primary"]),
                sparse=high*e["strong"]*(1.-e["primary"]),
                trust=(pos/4).tanh()*4.*e["strong"],
                mask=high*e["det"]*.75+local*.25)

def fuse(z,maps,recipe):
    y=z.clone()
    for name,value in recipe.items():
        if name=="bg":y[0].add_(value)
        elif value:y[1:].add_(maps[name],alpha=value)
    return y

