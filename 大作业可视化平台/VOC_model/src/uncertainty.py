"""Image-level percentile bootstrap. Draw identical image multiplicities for all tasks."""
import numpy as np
from metrics import ious,match
def distribution(y,p,gt,det,mats,draws=2000,seed=20261214):
    n=len(p)
    rng=np.random.default_rng(seed)
    mult=rng.multinomial(n,[1/n]*n,size=draws)
    pos=y>0;guess=p&(y!=0)
    tp=mult@(guess&pos).astype(np.int64)
    denom=mult@(pos.astype(np.int64)+guess.astype(np.int64))
    f=(2.*tp/np.maximum(denom,1)).mean(1)
    mat=np.einsum('bn,nij->bij',mult,mats)
    miou=np.nanmean(ious(mat),axis=1)
    hit=np.concatenate([match(a,g)>=0 for a,g in zip(det,gt,strict=True)])
    image=np.repeat(np.arange(n),[len(a) for a in det])
    raw=np.concatenate(det)
    order=np.argsort(-raw[:,5],kind='stable')
    counts=np.stack([np.bincount(g[1],minlength=20) for g in gt])
    total=mult@counts
    aps=np.zeros((draws,20))
    for k in range(20):
        idx=order[raw[order,4]==k]
        keep=hit[idx]
        for j in range(0,draws,100):
            weights=mult[j:j+100,image[idx]]
            rank=weights.cumsum(1)[:,keep]
            hits=weights[:,keep]
            precision=hits.cumsum(1)/np.maximum(1,rank)
            adj=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
            aps[j:j+100,k]=(adj*hits).sum(1)/np.maximum(1,total[j:j+100,k])
    ap50=aps.mean(1)
    return np.stack([f,ap50,miou,(f+ap50+miou)/3],1)
def interval(dist):
    return dict(draws=len(dist),unit='image',seed=20261214,percentile_95={key:np.quantile(z,[.025,.975]).tolist() for key,z in zip(['F1','AP50','mIoU','mean'],dist.T)})
