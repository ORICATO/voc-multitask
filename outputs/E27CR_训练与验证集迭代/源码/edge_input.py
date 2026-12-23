"""Class-independent box features and semantic boundary patches, in original coordinates."""
import numpy as np
from settings import area512
from val_metrics import overlaps
EDGE=32
MARGIN=.4
def selected(d):
    # Preserve the small-object detector and any of its outputs. Select only larger candidates.
    b=d["boxes"]
    return np.flatnonzero((area512(b,d["shape"])>=64**2)&(d["scores"]>=.009))[:60]

def patches(d,index,peers=None):
    b=d["boxes"][index].astype(np.float32);cat=d["labels"][index];sc=d["scores"][index]
    h,w=d["shape"]
    # Nearest-neighbour lookup on the 128x128 bank is used only for the new head.
    low=d["low"].astype(np.float32)
    peak=low.max(0)
    z=(low-peak[None]).clip(-35,0)
    p=np.exp(z);p/=p.sum(0,keepdims=True)
    soft=np.exp(z/3.);soft/=soft.sum(0,keepdims=True)
    delta=low-low[0:1]
    u=(np.arange(EDGE,dtype=np.float32)+.5)*(1.+2.*MARGIN)/EDGE-MARGIN
    wh=np.maximum(b[:,2:]-b[:,:2],1.)
    xy=(b[:,:2,None]+wh[:,:,None]*u[None,None,:])
    xs=np.floor(xy[:,0]*(128./w)).astype(int)
    ys=np.floor(xy[:,1]*(128./h)).astype(int)
    valid=((ys>=0)&(ys<128))[:,:,None]&((xs>=0)&(xs<128))[:,None,:]
    iy=ys.clip(0,127)[:,:,None];ix=xs.clip(0,127)[:,None,:]
    addresses=(cat[:,None,None],iy,ix)
    target=p[addresses];clr=soft[addresses];back=p[0,iy,ix]
    margin=(delta[addresses]*.035+.5).clip(0,1)
    # Low-res channel retaining uncertain responses beyond the hard mask.
    signed=(1.+z[addresses]/18.).clip(0,1)
    imap=np.stack([target,clr,margin,signed,1-back,valid],1)*valid[:,None,:,:]
    imap=(imap*255+.5).clip(0,255).astype(np.uint8)
    # Class-agnostic quality indicators, independent of validation targets.
    pool=d['pool_boxes'];ps=d["pool_scores"]
    pair=overlaps(b,pool)*(d["pool_labels"][None,:]==cat[:,None])
    support=(pair>=.55)
    kernel=(pair**3)*ps[None,:]
    mass=kernel.sum(1,keepdims=True)
    vote=kernel@pool/np.maximum(mass,1e-8)
    norm=np.column_stack([wh,wh])
    offset=np.where(mass>0,(vote-b)/norm,0).clip(-1,1)
    ref=d if peers is None else peers
    same=cat[:,None]==ref["labels"][None,:]
    ov=overlaps(b,ref["boxes"])
    if len(index) and peers is None:ov[np.arange(len(index)),index]=0.
    local=(same*ov*ref["scores"][None,:]).max(1,initial=0)
    foreign=((~same)*ov*ref["scores"][None,:]).max(1,initial=0)
    share=(p[cat].mean((1,2))/(wh.prod(1)/(h*w))).clip(0,2)
    scores=d["class_probabilities"][cat-1]
    image=d["image"][cat-1]
    center=target[:,12:20,12:20].mean((1,2))
    inside=target[:,7:25,7:25].mean((1,2))
    ring=(target.sum((1,2))-target[:,7:25,7:25].sum((1,2)))/(32**2-18**2)
    x=np.column_stack([sc, np.log(sc.clip(1e-5,1.)),scores,image,inside,center,ring,inside-ring,
        share,local,foreign,np.log1p(support.sum(1)),np.log1p((ps*support).sum(1)),
        (ps*support).max(1,initial=0),np.log1p(mass[:,0]),pair.max(1,initial=0),
        (ps*pair).max(1,initial=0),np.abs(offset).sum(1),
        wh[:,0]/w,wh[:,1]/h,np.log(wh[:,0]/wh[:,1]),(b[:,0]<1)|(b[:,1]<1)|(b[:,2]>w-1)|(b[:,3]>h-1),
        offset]).astype(np.float32)
    assert x.shape==(len(index),26) and np.isfinite(x).all()
    return imap,x

