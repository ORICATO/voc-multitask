"""Cross-branch evidence for ranking proposals. All score policies are shared over classes."""
import numpy as np
from settings import area512
from evaluation import overlaps
from suppression import select_boxes

KEYS=("boxes","scores","labels")
def only(det,keep):
    return {k:det[k][keep] for k in KEYS}

def concat(a,b):
    return {k:np.concatenate((a[k],b[k])) for k in KEYS}

def proposals_and_features(ref,p):
    size=area512(p["boxes"],ref["shape"])
    mask=(size<68**2)&(size>=5**2)
    pool=only(p,mask)
    b,s,l=(pool[k] for k in KEYS)
    idx=select_boxes(b,s,l,.55,limit=60)[0]
    d=only(pool,idx)
    boxes,score,label=[d[k] for k in KEYS]
    h,w=ref["shape"]
    # Box voting within the fine branch.
    iou=overlaps(boxes,b)*(label[:,None]==l)
    agree=(iou>=.55)
    weight=agree*(s[None,:]**4)
    vote=weight@b/np.maximum(weight.sum(1,keepdims=True),1.e-12)
    d["voted"]=(boxes+vote)*.5
    neigh=np.maximum(0,(agree*s).sum(1)-score)
    votes=((iou>=.65)&(s[None,:]>=score[:,None]*.7)).sum(1)
    # Confidence inside and just outside a box. A large object fragment often has no local boundary.
    wh=(boxes[:,2:]-boxes[:,:2]).clip(min=.1)
    center=(boxes[:,2:]+boxes[:,:2])*.5
    grid=np.linspace(-.8,.8,17,dtype=np.float32)
    coords=center[:,:,None]+wh[:,:,None]*grid
    xs=coords[:,0].astype(int).clip(0,w-1)
    ys=coords[:,1].astype(int).clip(0,h-1)
    membership=(ref['mask'][ys[:,:,None],xs[:,None,:]]==label[:,None,None])
    mid=membership[:,3:14,3:14]
    core=membership[:,6:11,6:11].mean((1,2))
    support=mid.mean((1,2))
    ring=(membership.sum((1,2))-mid.sum((1,2)))/168.
    # Agreement with regular FCOS predictions, image-level evidence, and nearby classes.
    same=label[:,None]==ref['labels']
    cross=overlaps(boxes,ref['boxes'])
    mutual=(cross*same).max(1,initial=0)
    conf=(cross*same*ref['scores']).max(1,initial=0)
    other=(cross*(~same)*ref['scores']).max(1,initial=0)
    cover=((np.minimum(boxes[:,None,2:],ref['boxes'][None,:,2:])-np.maximum(boxes[:,None,:2],ref['boxes'][None,:,:2])).clip(min=0)).prod(2)/wh.prod(1)[:,None]
    inside=(cover*same*(cross<.25)*ref['scores']).max(1,initial=0)
    prob=ref['confidence'][label-1]
    rawp=ref["p"][label-1]
    edge=(np.abs(boxes[:,0])<1)|(np.abs(boxes[:,1])<1)|(np.abs(boxes[:,2]-w)<1)|(np.abs(boxes[:,3]-h)<1)
    peer=overlaps(boxes,boxes)
    np.fill_diagonal(peer,0.)
    conflict=((label[:,None]!=label)*peer*score).max(1,initial=0)
    size=area512(boxes,ref["shape"])**.5
    # Deliberately omit class ID and absolute coordinates.
    f=np.stack([score,score**2,np.log(score.clip(.001,1)),np.log1p(neigh),np.log1p(votes),
                np.abs(boxes-vote).sum(1)/(wh.sum(1)+.01),support,core,ring,support-ring,
                prob,rawp,mutual,conf,other,inside,conflict,np.log(size),np.log(wh[:,0]/wh[:,1]),
                np.abs(np.log(wh[:,0]/wh[:,1])),edge,score*prob,score*support],axis=1)
    d["X"]=f.astype(np.float32)
    return d

def context_features(ref,d,raw):
    # Independent corroboration from pre-NMS FCOS, neighbouring hypotheses and image context.
    b,s,l=d["boxes"],d["scores"],d["labels"]
    n=len(s)
    if not n:return np.empty((0,35),dtype=np.float32)
    idx=np.argsort(-raw['scores'],kind='stable')[:1200]
    cross=overlaps(b,raw["boxes"][idx])*(l[:,None]==raw["labels"][idx])
    support=raw['scores'][idx]
    raw_agreement=(cross*support).max(1,initial=0)
    r1=(cross>.25)*support
    r2=(cross>.5)*support
    ov=overlaps(b,b)
    same=l[:,None]==l
    other=(~same)*(ov>.40)
    self_other=(s[None,:]*other).max(1,initial=0)
    margin=s-self_other
    rel=s/(.03+self_other)
    nonoverlap=(ov<.25)&same
    other_positions=(s*nonoverlap).max(1,initial=0)
    nearby=(ov>.15)&(ov<.5)&same
    support2=(s*nearby).max(1,initial=0)
    other_images=(s/(.08+other_positions))
    components=np.stack([raw_agreement,np.sqrt(raw_agreement),np.log1p(r1.sum(1)),np.log1p(r2.sum(1)),
                      r1.max(1,initial=0),self_other,margin,np.log(rel),other_positions,
                      support2,other_images,margin*d["X"][:,10]],axis=1)
    return np.column_stack([d["X"],components]).astype(np.float32)

def calibrated(x,policy):
    if policy["type"]=="raw":return x[:,0]
    if policy["type"]=="rules":
        raw=x[:,0]
        return raw * (.30+.70*np.sqrt(x[:,10]))*(.45+.55*np.sqrt((x[:,6]*3).clip(0,1))) * (1.-.7*x[:,15])
    raw=x[:,0].astype(np.float64)
    evidence=(.3+.7*np.sqrt(x[:,10].clip(0,1)))*(.6+.4*np.minimum(1,2*x[:,6]))
    evidence*=1.-.7*x[:,15].clip(0,1)
    independent=(2.0*raw**2.5*evidence).clip(0,1)
    if policy["type"]=="independent":return independent
    z=(x.astype(np.float64)-np.array(policy["mean"]))/np.array(policy["std"])
    logistic=1/(1+np.exp(-np.clip(z.clip(-5,5)@np.array(policy["w"])+policy["b"],-30,30)))
    if policy["type"]=="combined":
        # If the baseline lacks a nearby match, retain a discounted independent score.
        return np.maximum(logistic,independent)
    if policy["type"]!="logistic":raise ValueError("Unknown ranking policy")
    return logistic

def merge(ref,candidates,score,*,radius=48,threshold=.025,scale=1.,vote=False,overlap=.48,budget=8,mode="rank"):
    base=only(ref,slice(None))
    boxes=candidates["voted"] if vote else candidates["boxes"]
    score=np.minimum(score*scale,1.)
    keep=np.flatnonzero((area512(boxes,ref["shape"])<radius**2)&(score>=threshold))
    if not len(keep):
        return base
    order=keep[np.argsort(-score[keep],kind="stable")]
    p={"boxes":boxes[order],"labels":candidates["labels"][order],"scores":score[order]}
    same=p["labels"][:,None]==base["labels"]
    iou=overlaps(p["boxes"],base["boxes"])*same
    if mode=="fill":
        new=np.flatnonzero(iou.max(1,initial=0)<overlap)[:budget]
        hide=np.zeros(len(base['boxes']),dtype=bool)
    elif mode=="protect":
        # Preserve every base detection scoring at least 0.1. Replace overlaps only in the tail.
        blocked=((iou>=overlap)&(base["scores"][None,:]>=np.minimum(.1,p["scores"][:,None]))).any(1)
        new=np.flatnonzero(~blocked)[:budget]
        hide=(iou[new]>=overlap).any(0)
    elif mode=="rank":
        # A stronger auxiliary box may displace only a much weaker, same-object C box.
        blocked=((iou>=overlap)&(base["scores"][None,:]>=.65*p["scores"][:,None])).any(1)
        new=np.flatnonzero(~blocked)[:budget]
        hide=(iou[new]>=overlap).any(0)
    else: raise ValueError(mode)
    if not len(new):return base
    a=concat(only(base,~hide),only(p,new))
    return only(a,np.argsort(-a["scores"],kind="stable")[:100])

