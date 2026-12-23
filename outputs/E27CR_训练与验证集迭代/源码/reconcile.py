"""Calibrate, align and admit optional novel detections. No label information is read."""
import numpy as np
from settings import area512
from val_metrics import overlaps
from suppression import select_boxes
from fusion import mask_ratio
K=("boxes","labels","scores")

def choose(d,idx):
    return {k:d[k][idx] for k in K}
def reduce_dense(det,nms=.56):
    b,s,l=det["boxes"],det["scores"],det["labels"]
    pick,_=select_boxes(b,s,l,nms,limit=100)
    return {k:v[pick] for k,v in det.items()}

def evidence(ref,d,*,compact=False):
    box,lab,conf=(d[k] for k in K)
    f,g,p=(ref[k] for k in K)
    tag=ref["class_probabilities"]
    rc=mask_ratio(ref["mask"],box,lab)
    sup=.42+.58*np.sqrt((rc*4.).clip(0,1))
    qs=conf*sup*(.7+.3*tag[lab-1])*(.55+.45*d["quality"])
    # Local voting across neighboring predictions of the same original label.
    matches=(g[:,None]==lab)
    sim=overlaps(f,box)*matches
    win=(sim>.30)*sim**2*conf[None,:]**1.5
    amount=win.sum(1,keepdims=True)
    voted=np.where(amount>1.e-9,win@box/np.maximum(1.e-10,amount),f)
    if compact:
        return dict(new_score=qs,voted=voted,sim=sim,large=area512(f,ref["shape"])>=64**2)
    agree=((sim**1.5)*conf[None,:]).max(1,initial=0)
    ov=sim.max(1,initial=0)
    comp=overlaps(f,f)*(g[:,None]==g)
    stronger=comp*(p[:,None]<p[None,:])*p[None,:]
    raw=(sim*conf).max(1,initial=0)
    return dict(new_score=qs,voted=voted,agree=agree,sim=sim,overlap=ov,raw=raw,
                conflict=stronger.max(1,initial=0),large=area512(f,ref["shape"])>=64**2)

def reconcile(ref,d,t,*,move=0.,rank=0.,admit=0.,limit=.55,method="blend",suppress=0.,size=32,budget=6):
    b=ref["boxes"].copy()
    s=ref["scores"].astype(float)
    l=ref["labels"].copy()
    ok=t["large"]
    idx=np.flatnonzero(ok)
    strength=t["agree"][idx]
    if move:
        # Use the second head only when it has local evidence for the same class.
        factor=move*np.sqrt((strength/.3).clip(0,1))
        if method=="adaptive":factor*=1.-s[idx]*.65
        b[idx]+=factor[:,None]*(t["voted"][idx]-b[idx])
    if rank:
        old=s[idx]
        q=t["raw"][idx]
        if method=="gain":updated=old+rank*q*(1.-old)
        elif method=="reward":updated=old*(.25+.75*np.sqrt(np.minimum(1,2*q)))**rank
        elif method=="odds":
            ratio=((.035+q)/.45)**rank
            updated=old*ratio/(1.-old+old*ratio)
        else:updated=old**(1.-rank)*(.015+.985*q)**rank
        s[idx]=updated.clip(0,1)
    if suppress:
        s[idx]*=np.exp(-suppress*t["conflict"][idx]**2)
    if admit:
        new=admit*t["new_score"]
        select=(new>.009)&(area512(d["boxes"],ref["shape"])>=size**2)
        candidates=np.flatnonzero(select)
        if len(candidates):
            agree=overlaps(d["boxes"][select],b)*(d["labels"][select,None]==l)
            candidates=candidates[agree.max(1,initial=0)<limit]
            take=candidates[np.argsort(-new[candidates],kind="stable")[:budget]]
            weakest=idx[np.argsort(s[idx],kind="stable")]
            for a,j in zip(take,weakest):
                if new[a]<=s[j]:break
                b[j]=d["boxes"][a];s[j]=new[a];l[j]=d["labels"][a]
    order=np.argsort(-s,kind="stable")
    return dict(boxes=b[order],labels=l[order],scores=s[order])

