"""Inference primitives. Network input excludes filenames and targets."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms
from network import Joint
from data import resize_eval,normalize

def new_net(weights,device,width=128):
    model=Joint(False,0.,width)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    return model.eval().to(device,memory_format=torch.channels_last).requires_grad_(False)
def inputs(xs,side,device):
    ims,v,geos=zip(*(resize_eval(x,side) for x in xs))
    x=normalize(torch.from_numpy(np.stack(ims)).to(device))
    return x,torch.from_numpy(np.stack(v)).to(device),geos
def restore(z,geo):
    w,h,a,b,dx,dy=geo
    s=z.shape[-1]*4
    x=F.interpolate(z[None],(s,s),mode='bilinear',align_corners=False)[0,:,dy:dy+b,dx:dx+a]
    return F.interpolate(x[None],(h,w),mode='bilinear',align_corners=False)[0]
def max_class(p,c):
    return p.new_zeros(20).scatter_reduce_(0,c,p,reduce='amax',include_self=True)
def candidates(out,i,geo,nms=.56,top=120):
    logits,pred,bins,xy,st=out
    w,h,a,b,x,y=geo
    ok=(xy[:,0]>=x)&(xy[:,0]<x+a)&(xy[:,1]>=y)&(xy[:,1]<y+b)
    raw=(logits[i].sigmoid()*ok[:,None]).flatten()
    vals,idx=raw.topk(min(1500,len(raw)))
    pt=idx//20;c=idx%20
    boxes=pred[i,pt].clone()
    boxes[:,::2]=(boxes[:,::2]-x).clamp(0,a)*w/a
    boxes[:,1::2]=(boxes[:,1::2]-y).clamp(0,b)*h/b
    keep=((boxes[:,2:]-boxes[:,:2]).amin(1)>=1.5)&(vals>=.002)
    boxes,vals,c,pt=boxes[keep],vals[keep],c[keep],pt[keep]
    take=batched_nms(boxes,vals,c,nms)[:top]
    qual=bins[i,pt[take]].softmax(-1).topk(2,-1).values.sum(-1).mean(-1)
    return boxes[take],vals[take],c[take],qual
def native(out,i,geo):
    (global_logits,local_logits),d,(seg,aux)=out
    w,h,a,b,dx,dy=geo
    z=restore(seg[i],geo)
    boxes,conf,c,q=candidates(d,i,geo)
    prob=z.softmax(0)
    # Sample foreground intensity in a regular grid inside each candidate.
    t=(torch.arange(9,device=z.device)+.5)/9
    xs,ys=(boxes[:,:2,None]+(boxes[:,2:,None]-boxes[:,:2,None])*t).long().unbind(1)
    support=prob[c[:,None,None]+1,ys[:,:,None].clamp(0,h-1),xs[:,None,:].clamp(0,w-1)].mean((1,2))
    peak=prob[1:].flatten(1).amax(1)
    mass=prob[1:].square().mean((1,2))
    return dict(g=global_logits[i].sigmoid(),l=local_logits[i].sigmoid(),z=z,
                boxes=boxes,d=conf,c=c,q=q,support=support,peak=peak,mass=mass)
def quantize(det,shape):
    h,w=shape
    a=det.copy()
    a[:,:2]=np.floor(a[:,:2]);a[:,2:4]=np.ceil(a[:,2:4])
    a[:,:4]=a[:,:4].clip(0,[w,h,w,h])
    return a[((a[:,2:4]-a[:,:2])>=2).all(1)]
def finish(r,mode='joint'):
    p=.5*(r['g']+r['l']);c=r['c'];d=r['d']
    if mode=='native':
        prob=p;score=d;z=r['z']
    elif mode=='joint':
        area=(r['mass']/.018).clamp(0,1).sqrt()
        local=(r['support']/.25).clamp(0,1).sqrt()
        strongest=max_class(d*(.72+.28*local),c)
        prob=(.31*p+.55*strongest+.14*area).clamp(0,1)
        score=d*(.62+.23*p[c]+.15*local)
        z=r['z'].clone()
        z[1:]+=(.35-1.6*(1.-torch.maximum(p,strongest)).square())[:,None,None]
    else:raise ValueError(mode)
    cutoff=.5 if mode=='native' else .39
    order=torch.argsort(score,descending=True,stable=True)[:100]
    det=torch.cat([r['boxes'],c[:,None],score[:,None]],1)[order].cpu().numpy()
    det=det[det[:,5]>=.003]
    mask=z.argmax(0).to(torch.uint8).cpu().numpy()
    return dict(prob=prob.cpu().numpy(),present=(prob>=cutoff).cpu().numpy(),mask=mask,float_det=det,det=quantize(det,mask.shape))
