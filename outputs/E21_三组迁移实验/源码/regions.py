"""Candidate evaluation and pooling with a protected small-object path."""
import numpy as np
from settings import area512
from val_metrics import overlaps
from suppression import select_boxes
from edge_input import selected

def candidates(d):
    # Candidate additions are never allowed to displace any sub-64 box.
    h,w=d["shape"]
    ix=selected(d)
    source=d["pool_boxes"];l=d["pool_labels"];s=d["pool_scores"]
    ok=(area512(source,(h,w))>=64**2)&(s>.02)
    b,l,s=source[ok],l[ok],s[ok]
    keep,_=select_boxes(b,s,l,.67,limit=140)
    b,l,s=b[keep],l[keep],s[keep]
    overlap=overlaps(b,d["boxes"])*(l[:,None]==d["labels"])
    fresh=np.flatnonzero(overlap.max(1,initial=0)<.70)[:32]
    return {"index":ix,"boxes":np.vstack([d["boxes"][ix],b[fresh]]),"labels":np.r_[d["labels"][ix],l[fresh]],
            "scores":np.r_[d["scores"][ix],s[fresh]]}

def adjust(d,raw,c,update=0.,rank=0.,signal="joint",gate="uniform",penalty=0.,supplement=0.,relabel=0.,align=0.,edge=None):
    idx=c["index"]
    b=d["boxes"].copy()
    s=d["scores"].astype(float)
    l=d["labels"]
    top=len(idx)
    if len(c["boxes"])==0:return dict(boxes=b,scores=s,labels=l.copy())
    likelihood=raw["category"][:,1:]
    cat=likelihood[np.arange(len(likelihood)),c["labels"]-1]
    iou,p30,p50,p75=raw["quality"].T
    values={"joint":np.sqrt(cat*p50),"geometry":iou,"strict":np.sqrt(p50*p75),
            "semantic":cat,"presence":1-raw["category"][:,0],"mix":.45*cat+.30*p50+.25*iou}
    quality=values[signal].clip(0,1)
    if rank:
        factor=(.05+.95*quality[:top])**rank
        s[idx]*=factor
    if update:
        progress={"uniform":1.,"conf":p30[:top],"weak":1.-d["scores"][idx],
                  "sure":np.sqrt(d["scores"][idx]),"large":(area512(b[idx],d["shape"])>=96**2).astype(float),
                  "dynamic":np.clip(1.-.85*p75[:top],.15,1.)}[gate]
        amount=np.broadcast_to(update*progress,(top,))
        shift=raw["corrected"][:top]-b[idx]
        b[idx]+=amount[:,None]*shift
    if align:
        assert np.array_equal(edge["index"],idx)
        b[idx]+=align*(edge["corrected"]-b[idx])
    if penalty:
        # A soft penalty for duplicate large detections that end up close after alignment.
        same=l[idx,None]==l
        cross=overlaps(b[idx],b)
        stronger=(s[idx,None]<s[None,:])&same
        competition=(stronger*cross*s[None,:]).max(1,initial=0)
        s[idx]*=np.exp(-penalty*competition**2)
    if supplement or relabel:
        # Additional candidates: (a) raw, (b) a competing label with region support.
        labels=c["labels"].copy()
        box=c["boxes"]*.25+raw["corrected"]*.75
        p=d["class_probabilities"]
        prob=supplement*np.sqrt(c["scores"].clip(0,1))*cat*iou*(.35+.65*p[labels-1])
        prob[:top]=0
        if relabel:
            alt=likelihood.argmax(1)
            val=likelihood[np.arange(len(alt)),alt]
            score=(relabel*np.sqrt(c["scores"].clip(0,1))*val*iou*(.18+.82*p[alt]))
            eligible=(alt+1!=labels)&(val>.08)
            prob=np.r_[prob,score[eligible]]
            labels=np.r_[labels,alt[eligible]+1]
            box=np.vstack([box,box[eligible]])
        valid=(prob>=.012)&(area512(box,d["shape"])>=64**2)
        box,prob,labels=box[valid],prob[valid],labels[valid]
        if len(box):
            cross=overlaps(box,b)*(labels[:,None]==l)
            valid=(cross.max(1,initial=0)<.53)
            box,prob,labels=box[valid],prob[valid],labels[valid]
            keep,_=select_boxes(box,prob,labels,.48,limit=6)
            # Replace only lower-scoring large candidates; never remove a small proposal.
            allowed=np.flatnonzero(area512(d["boxes"],d["shape"])>=64**2)
            remove=allowed[np.argsort(s[allowed],kind="stable")]
            l=l.copy()
            for a,j in zip(keep,remove):
                if prob[a]<=s[j]:break
                b[j],l[j],s[j]=box[a],labels[a],prob[a]
    sort=np.argsort(-s,kind="stable")
    return dict(boxes=b[sort],scores=s[sort],labels=l[sort])

def load_results(f):
    with np.load(f,allow_pickle=False) as src:
        div=src["n"].cumsum()[:-1]
        keys=("corrected","quality","category")
        return [dict(zip(keys,row)) for row in zip(*[np.split(src[k],div) for k in keys],strict=True)]

