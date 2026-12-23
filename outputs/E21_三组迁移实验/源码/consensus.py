"""Second-stage local box consensus. Only the original large candidates are updated."""
import numpy as np
from settings import area512
from val_metrics import overlaps
def field(d,r,c):
    ix=c["index"]
    b=d["boxes"][ix].astype(np.float64);labels=d["labels"][ix]
    old=d["scores"][ix];n=len(ix)
    est=r["corrected"]
    assoc=r["category"][np.arange(len(est)),c["labels"]]
    iou,p30,p50,p75=r["quality"].T
    # Raw pre-NMS and retained main proposals vote only for the same predicted class.
    sim=overlaps(b,c["boxes"])*(labels[:,None]==c["labels"])
    weights=(sim>=.38)*sim**1.25*c["scores"][None,:]**.5
    strength=(assoc**.65*p50*iou)[None,:]
    vote=weights*strength**2
    denom=vote.sum(1,keepdims=True)
    voted=np.where(denom>1.e-6,vote@est/np.maximum(denom,1.e-9),b)
    agreement=np.maximum(0,(weights*strength).sum(1)-old**.5*strength[0,:n])
    votes=((sim>=.4)*strength).max(1,initial=0)
    foreground=(1.-r["category"][:n,0]).clip(0,1)
    closest=overlaps(b,b)*(labels[:,None]==labels)
    stronger=(old[:,None]<old[None,:])
    competition=(closest*stronger*old[None,:]).max(1,initial=0)
    signals={"semantic":assoc[:n],"support":np.sqrt(votes*assoc[:n]),"iou":np.sqrt(assoc[:n]*iou[:n]),
        "strict":np.sqrt(p75[:n]*assoc[:n]),"agreement":np.sqrt(assoc[:n]*(.15+.85*agreement.clip(0,1))),
        "confidence":(assoc[:n]+foreground)*.5,"geometry":iou[:n]}
    return dict(index=ix,voted=voted,corrected=est[:n],signals=signals,competition=competition,
                high=p75[:n],quality=iou[:n],presence=d["class_probabilities"][labels-1])

def apply_field(d,t,*,amount=.5,weight=.25,rule="semantic",gate="adaptive",vote=.0,shrink=1.,suppress=.0,blend="product"):
    ix=t["index"]
    b=d["boxes"].copy()
    s=d["scores"].astype(float)
    if len(ix):
        conf=s[ix]
        strength={"all":1.,"adaptive":1.-.85*t["high"],"weak":1.-conf,
                  "mix":.5+.5*(1.-conf),"confident":np.sqrt(conf),
                  "strong":np.sqrt(t["quality"]),"adjust":np.clip(.95-t["quality"],.15,.85)*2}[gate]
        alpha=np.broadcast_to(strength*amount,(len(ix),))[:,None].clip(0,1)
        dest=t["corrected"]*(1-vote)+vote*t["voted"]
        change=b[ix]*(1.-alpha)+dest*alpha
        if shrink!=1:
            wh=change[:,2:]-change[:,:2]
            change+=np.c_[wh,-wh]*((1-shrink)*.5)
            h,w=d["shape"]
            change=change.clip(0,[w,h,w,h])
        b[ix]=change
        q=t["signals"][rule].clip(0.,1.)
        if blend=="product":
            score=conf*(.05+.95*q)**weight
        elif blend=="geometric":
            score=conf**(1-weight)*(.01+.99*q)**weight
        elif blend=="odds":
            factor=((.05+.95*q)/.75)**(1.8*weight)
            score=conf*factor/(1.-conf+conf*factor)
        elif blend=="bounded":
            score=conf*((.01+.99*q)/.82)**weight
        else:raise KeyError(blend)
        s[ix]=np.minimum(1.,score*np.exp(-suppress*t["competition"]**2))
    order=np.argsort(-s,kind="stable")
    return dict(boxes=b[order],scores=s[order],labels=d["labels"][order])

