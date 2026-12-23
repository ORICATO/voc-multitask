"""Agreement-gated transfer of box geometry, scoring, and coverage; original P2 boxes stay frozen."""
from rstudy import *
from reconcile import evidence,reduce_dense
from fusion import mask_ratio
from suppression import select_boxes
def context(ref,d,*,compact=False):
    t=evidence(ref,d,compact=compact)
    iou=t["sim"]
    ix=np.argmax(iou**2*d['scores'][None,:],1) if iou.shape[1] else np.zeros(len(ref['labels']),int)
    if iou.shape[1]:
        t["pair"]=iou[np.arange(len(ix)),ix]
        t["core"]=d["boxes"][ix]
        t["peak"]=d["scores"][ix]
        t["validity"]=d["quality"][ix]
    else:
        t["core"]=ref["boxes"]
        for k in ("pair","peak","validity"):t[k]=np.zeros(len(ix))
    t["blend"]=.7*t["core"]+.3*t["voted"]
    if not compact:t["mask"]=mask_ratio(ref["mask"],ref["boxes"],ref["labels"])
    sim=overlaps(ref["boxes"],ref["boxes"])
    stronger=(ref["labels"][:,None]==ref["labels"])&(ref["scores"][:,None]<ref["scores"])
    t["peers"]=(sim*stronger).max(1,initial=0)
    if not compact:t["class"]=ref["class_probabilities"][ref["labels"]-1]
    return t

def merge(ref,d,t,move=.50,geometry="match",strength=0.,rank="support",supply=.38,budget=5,limit=.58,adjust=1.,
          reliability=0.,cap=False,novel="standard"):
    b=ref["boxes"].copy()
    s=ref["scores"].astype(float)
    l=ref["labels"].copy()
    ok=t["large"]
    sim=t["pair"]
    qs=t["peak"]; q=t["validity"]
    support=(qs*sim).clip(0,1)
    if move:
        if geometry=="match":
            weight=((sim-.43)/.28).clip(0,1)*np.sqrt((qs/.35).clip(0,1))
        elif geometry=="strong":
            weight=((sim>=.5)&(qs>=.3)).astype(float)
        elif geometry=="quality":
            weight=(sim>=.425)*np.sqrt(q*qs)
        elif geometry=="boundary":
            weight=(sim>=.45)*np.sqrt((qs/.40).clip(0,1))*(1.-s*.45)
        else: raise ValueError(geometry)
        alpha=np.minimum(1.,move*weight[ok,None])
        if cap:alpha*=np.clip((1.-s[ok,None])/.25,.1,1.)
        b[ok]+=alpha*(t["blend"][ok]-b[ok])
        if adjust!=1:
            wh=b[ok,2:]-b[ok,:2]
            h,w=ref["shape"]
            b[ok]=(b[ok]+np.column_stack([wh,-wh])*((1-adjust)*.5)).clip(0,[w,h,w,h])
    if strength:
        if rank=="support":
            factor=(.5+.5*support)**strength
        elif rank=="conditional":
            factor=np.exp(strength*(support-.55))
        elif rank=="fg":
            factor=(.6+.4*np.sqrt(np.minimum(1,4*t["mask"])))**strength
        elif rank=="class":
            factor=(.5+.5*t["class"])**strength
        elif rank=="peers":
            factor=np.exp(-strength*t["peers"]**2)
        elif rank=="protected":
            # Do not penalize a second object as much when it has independent geometric support.
            factor=np.exp(-strength*t["peers"]**2*(1.-support))
        elif rank=="joint":
            factor=(.5+.5*support)**strength*np.exp(-strength*t["peers"]**2)
        else:raise KeyError(rank)
        s[ok]=(s[ok]*factor[ok]).clip(0,1)
    if reliability:
        # Stabilize log odds by adding 0.001 to the numerator and denominator.
        score=s[ok]
        a=np.log((score+.001)/(1.001-score))+reliability*(support[ok]-.30)
        s[ok]=1./(1.+np.exp(-a))
    if supply:
        z=supply*t["new_score"]
        if novel=="sharp":
            z=supply*np.sqrt(t["new_score"]*d["scores"])*d["scores"]**.5
        elif novel=="tempered":
            z=supply*t["new_score"]**1.5
        eligible=(z>=.009)&(area512(d["boxes"],ref["shape"])>=32**2)
        j=np.flatnonzero(eligible)
        if len(j):
            other=overlaps(d["boxes"][j],b)*(d["labels"][j,None]==l)
            valid=j[other.max(1,initial=0)<limit]
            take=valid[np.argsort(-z[valid],kind="stable")[:budget]]
            replace=np.flatnonzero(ok)
            replace=replace[np.argsort(s[replace],kind="stable")]
            for a,k in zip(take,replace):
                if z[a]<=s[k] or s[k]>=.05:break
                s[k]=z[a];l[k]=d["labels"][a];b[k]=d["boxes"][a]
    order=np.argsort(-s,kind="stable")
    return dict(boxes=b[order],labels=l[order],scores=s[order])

def grid():
    for m in [.0,.30,.55,.80]:
        for g in (["match"] if m==0 else ["match","strong","quality","boundary"]):
            for r,k in [("support",0.),("conditional",.15),("support",.5),("peers",.8),("class",.5),("fg",.5),("joint",.4)]:
                yield dict(move=m,geometry=g,strength=k,rank=r,supply=.38,budget=5,limit=.58)
def run(epochs):
    ns,ds,gt=dev_set()
    from measure import metrics
    base=metrics(ds,gt)
    rows=[]
    for epoch in epochs:
        d=[reduce_dense(bank("dense"+str(epoch),n)) for n in ns]
        tables=[context(q,p) for q,p in zip(ds,d)]
        chunk=[]
        for cfg in grid():
            z=[merge(q,p,t,**cfg) for q,p,t in zip(ds,d,tables)]
            chunk.append(dict(epoch=epoch,**cfg,**metrics(z,gt)))
        rows+=chunk
        valid=[v for v in chunk if v["sHit50"]>=base['sHit50'] and v['fp50']<=base["fp50"] and v["tp50"]>=base["tp50"]-4 and v["AP50"]>=base["AP50"]]
        for k in ["AP50","AP75","balance"]:
            q=max(valid or chunk,key=lambda r:r[k] if k!="balance" else r["AP50"]+.13*r["AP75"])
            print(epoch,k,*[q[f] for f in ("move","geometry","rank","strength","AP50","AP75","hit50","hit75","tp50","fp50")],flush=True)
        save_csv(ROOT/"transfer_dev.csv",rows)
if __name__=="__main__":
    run([12,16,20,24,28,32])

