"""One call to the shared backbone, then global, dense, semantic and local heads."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms
from network import Joint
from regions import Regions
from anchorfree import FineHead
from infer import candidates,restore,inputs

def decode_fine(out,i,geo,nms=.60,top=32):
    logits,pred,ctr,xy,step=out
    w,h,a,b,x,y=geo
    inside=(xy[:,0]>=x)&(xy[:,0]<x+a)&(xy[:,1]>=y)&(xy[:,1]<y+b)
    raw=(logits[i].sigmoid()*(ctr[i].sigmoid()*inside)[:,None]).flatten()
    vals,idx=raw.topk(min(2200,len(raw)))
    pt=idx//20;c=idx%20
    boxes=pred[i,pt].clone()
    boxes[:,::2]=(boxes[:,::2]-x).clamp(0,a)*w/a
    boxes[:,1::2]=(boxes[:,1::2]-y).clamp(0,b)*h/b
    keep=((boxes[:,2:]-boxes[:,:2]).amin(1)>=1.5)&(vals>=.000025)
    boxes,vals,c,pt=boxes[keep],vals[keep],c[keep],pt[keep]
    take=batched_nms(boxes,vals,c,nms)[:top]
    return boxes[take],vals[take].sqrt(),c[take],ctr[i,pt[take]].sigmoid()

def sample_prob(prob,boxes,c):
    h,w=prob.shape[-2:]
    t=(torch.arange(11,device=boxes.device)+.5)/11
    xs,ys=(boxes[:,:2,None]+(boxes[:,2:,None]-boxes[:,:2,None])*t).long().unbind(1)
    return prob[c[:,None,None]+1,ys[:,:,None].clamp(0,h-1),xs[:,None,:].clamp(0,w-1)].mean((1,2))
class Unified(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.core=Joint(False,0.,width)
        self.extra=nn.ModuleDict(dict(roi=Regions(),fine=FineHead()))
    def forward(self,x,v,geos):
        out,f=self.core(x,v,return_features=True)
        (glob,loc),dense,(seg,coarse)=out
        fine=self.extra['fine'](f)
        side=x.shape[-1]
        grouped=[];rois=[]
        for i,geo in enumerate(geos):
            w,h,a,b,dx,dy=geo
            A=candidates(dense,i,geo,.61,32)
            B=decode_fine(fine,i,geo)
            boxes,score,cat,quality=(torch.cat(pair) for pair in zip(A,B))
            source=torch.cat([torch.zeros_like(A[2]),torch.ones_like(B[2])])
            grouped.append(dict(box=boxes,score=score,cat=cat,qual=quality,source=source))
            coord=boxes*boxes.new_tensor([a/w,b/h]*2)+boxes.new_tensor([dx,dy]*2)
            rois.append(coord/side)
        n=max(1,max(map(len,rois)))
        rois=torch.stack([F.pad(z,(0,0,0,n-len(z))) for z in rois])
        cls,q,m,o,_,_=self.extra['roi'](f,rois)
        for i,(r,geo) in enumerate(zip(grouped,geos)):
            sl=slice(i*n,i*n+len(r['box']))
            z=restore(seg[i],geo)
            p=z.softmax(0)
            r.update(geo=geo,g=glob[i].sigmoid(),l=loc[i].sigmoid(),roi=cls[sl].softmax(1),
                     rq=q[sl].sigmoid(),lm=m[sl],offset=o[sl],seg=seg[i],aux=coarse[i],
                     support=sample_prob(p,r['box'],r['cat']),peak=p[1:].flatten(1).amax(1),
                     mass=p[1:].square().mean((1,2)))
        return grouped
def construct(folder,ep,region_epoch,width,device='cuda',name='regions'):
    from protocol import read,sha
    file=folder/f'ema_{ep:02d}.pt';reg=folder/name/f'ema_{region_epoch:02d}.pt'
    cfg=read(folder/name/'config.json')
    assert cfg['init']==sha(file)
    model=Unified(width)
    model.core.load_state_dict(torch.load(file,map_location='cpu',weights_only=True),strict=True)
    model.extra.load_state_dict(torch.load(reg,map_location='cpu',weights_only=True),strict=True)
    return model.eval().to(device,memory_format=torch.channels_last).requires_grad_(False)
def numpy_record(record):
    import numpy as np
    return {k:(np.array(v) if k=='geo' else v.detach().cpu().numpy()) for k,v in record.items()}
