"""Original-resolution semantic prediction with optional localized class evidence."""
import numpy as np
import torch
import torch.nn.functional as F
from infer import restore
from policy import maxima,detect,image_scores

def logits(r,device):
    return restore(torch.as_tensor(r['seg'],device=device,dtype=torch.float32),[int(k) for k in r['geo']])
def fields(r,p,det,idx,device):
    h,w=map(int,r['geo'][1::-1])
    hi=logits(r,device)
    evidence=torch.zeros_like(hi[1:])
    strongest=maxima(det[:,4].astype(int),det[:,5])
    rel=np.maximum.reduce((p,strongest,.8*r['l']))
    prior=torch.as_tensor(rel,device=device,dtype=torch.float32)[:,None,None]
    yy=torch.arange(h,device=device,dtype=torch.float32)+.5
    xx=torch.arange(w,device=device,dtype=torch.float32)+.5
    active=np.nonzero(det[:,5]>.08)[0][:16]
    for j in active:
        index=idx[j]
        box=r['box'][index]
        c=int(det[j,4])
        quality=r['roi'][index,c+1]*r['rq'][index,2]
        gain=float(np.sqrt(det[j,5]*(.25+.75*quality)))
        if gain<.12:continue
        xa,ya,xb,yb=map(float,box)
        ex=(xb-xa)*.9;ey=(yb-ya)*.9
        mx=(xa+xb)/2;my=(ya+yb)/2
        l=max(0,int(mx-ex));rr=min(w,int(mx+ex+1))
        t=max(0,int(my-ey));bt=min(h,int(my+ey+1))
        if min(rr-l,bt-t)<1:continue
        gy,gx=torch.meshgrid((yy[t:bt]-my)/max(1.,ey),(xx[l:rr]-mx)/max(1.,ex),indexing='ij')
        grid=torch.stack([gx,gy],-1)
        mask=torch.as_tensor(r['lm'][index],device=device,dtype=torch.float32)
        resp=F.grid_sample(mask[None,None],grid[None],align_corners=False)[0,0]
        edge=(3.-grid.abs().amax(-1)*3.).clamp(0,1)
        score=(2.*resp.sigmoid()-1.).clamp_min(0)*edge*gain
        evidence[c,t:bt,l:rr]=torch.maximum(evidence[c,t:bt,l:rr],score)
    return hi,evidence,prior
def compose(maps,pol):
    z,evidence,prior=maps
    out=z.clone()
    out[1:]+=pol['bias']-pol['penalty']*(1.-prior).square()+pol['mask']*evidence
    return out.argmax(0).to(torch.uint8).cpu().numpy()
def final_prediction(r,pol,device='cuda'):
    p=image_scores(r,pol)
    det,f,idx=detect(r,p,pol)
    maps=fields(r,p,f,idx,device)
    mask=compose(maps,pol)
    return dict(prob=p,present=p>=pol['threshold'],det=det,float_det=f,mask=mask)
