"""Additional task-aligned, distributional box prediction on frozen C2-C5 features."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

def conv(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride=stride,padding=k//2,bias=False),nn.GroupNorm(16,b),nn.SiLU())

class DistributionHead(nn.Module):
    strides=(8,16,32)
    bins=16
    def __init__(self,width=128):
        super().__init__()
        self.proj=nn.ModuleList([conv(ch,width,1) for ch in [256,512,1024]])
        self.detail=nn.Sequential(nn.PixelUnshuffle(2),conv(128*4,width,1))
        self.top=conv(width,width)
        self.up=nn.ModuleList([conv(width*2,width) for _ in range(2)])
        self.down=nn.ModuleList([conv(width,width,3,2) for _ in range(2)])
        self.merge=nn.ModuleList([conv(width*2,width) for _ in range(3)])
        self.loc=nn.Sequential(conv(width,width),conv(width,width),nn.Conv2d(width,4*(self.bins+1),1))
        self.cls=nn.Sequential(conv(width,width),conv(width,width),nn.Conv2d(width,20,1))
        nn.init.constant_(self.cls[-1].bias,-4.6)
        self.register_buffer("dist",torch.arange(self.bins+1,dtype=torch.float32))
        with torch.no_grad():
            self.loc[-1].bias.copy_((-.24*(self.dist-3.5).abs()).repeat(4))
    def forward(self,feats):
        lat=[p(x) for p,x in zip(self.proj,feats[1:],strict=True)]
        lat[2]=self.top(lat[2])
        for k in (1,0):
            lat[k]=self.up[k](torch.cat([lat[k],F.interpolate(lat[k+1],scale_factor=2.,mode='nearest')],1))
        lat[0]=self.merge[0](torch.cat([lat[0],self.detail(feats[0])],1))
        for k in (1,2):
            lat[k]=self.merge[k](torch.cat([lat[k],self.down[k-1](lat[k-1])],1))
        logits=[];bins=[];xy=[];step=[]
        for lv,s in zip(lat,self.strides):
            b,_,h,w=lv.shape
            logits.append(self.cls(lv).flatten(2).transpose(1,2).float())
            bins.append(self.loc(lv).flatten(2).transpose(1,2).reshape(b,-1,4,self.bins+1).float())
            ty,tx=torch.meshgrid(torch.arange(h,device=lv.device,dtype=torch.float32),torch.arange(w,device=lv.device,dtype=torch.float32),indexing="ij")
            xy.append((torch.stack([tx,ty],-1).view(-1,2)+.5)*s)
            step.append(tx.new_full((h*w,),s))
        scores=torch.cat(logits,1);out=torch.cat(bins,1);point=torch.cat(xy);stride=torch.cat(step)
        probs=out.softmax(-1)
        extent=(probs*self.dist).sum(-1)*stride[None,:,None]
        pred=torch.cat([point[None]-extent[:,:,:2],point[None]+extent[:,:,2:]],-1)
        return scores,pred,out,point,stride

def overlap(pred,gt):
    lo=torch.maximum(pred[...,:2],gt[...,:2]);hi=torch.minimum(pred[...,2:],gt[...,2:])
    common=(hi-lo).clamp_min(0).prod(-1)
    union=(pred[...,2:]-pred[...,:2]).prod(-1)+(gt[...,2:]-gt[...,:2]).prod(-1)-common
    return common/union.clamp_min(1.e-6),union

@torch.no_grad()
def assign(out,boxes,cats,progress):
    logits,pred,_,xy,st=out
    # Vectorized assignment to the most suitable points across pyramid levels.
    lo=boxes[:,:,:2];hi=boxes[:,:,2:]
    ctr=.5*(lo+hi);wh=(hi-lo).clamp_min(1.)
    offset=(xy[None,None]-ctr[:,:,None]).abs()
    half=wh[:,:,None,:]*.5
    permitted=((offset<half).all(-1)&((offset+half).amax(-1)<15.95*st)&(cats[:,:,None]>=0))
    center=(offset/(half+.01)).square().sum(-1)
    distance=offset.amax(-1)/st
    level=(torch.log2(wh.prod(-1).sqrt()[:,:,None]/(st*8.))).square()
    prior=torch.exp(-center-.50*level-.16*distance.square())
    iou,_=overlap(pred[:,None],boxes[:,:,None])
    category=logits.sigmoid().transpose(1,2).gather(1,cats.clamp_min(0)[:,:,None].expand(-1,-1,len(st)))
    quality=(category+.002).pow(.5)*(iou+.01).pow(4.)
    value=prior.pow(1.0-.65*progress)*quality.pow(progress)
    v,k=(value*permitted).topk(10,dim=-1)
    picked=torch.zeros_like(value).scatter_(2,k,v)
    best,which=picked.max(1)
    valid=best>1e-10
    batch=torch.arange(len(boxes),device=boxes.device)[:,None]
    denom=picked.amax(-1).clamp_min(1.e-9)
    ioupeak=(iou*(picked>1.e-10)).amax(-1)
    target=(best/denom[batch,which]).sqrt()*ioupeak[batch,which].clamp_min(.4)
    return valid,which,target.clamp(0,1)

def losses(out,boxes,cats,progress):
    logits,pred,binlogits,xy,st=out
    valid,which,y=assign(out,boxes,cats,progress)
    bi,pi=torch.where(valid);gi=which[bi,pi]
    gt=boxes[bi,gi]
    weight=y[bi,pi]
    normal=weight.sum().clamp_min(1.)
    conf=torch.zeros_like(logits)
    conf[bi,pi,cats[bi,gi]]=weight
    fw=torch.where(conf>0,conf,.75*logits.sigmoid().square())
    cls=(fw*F.binary_cross_entropy_with_logits(logits,conf,reduction="none")).sum()/normal
    p=pred[bi,pi]
    iou,union=overlap(p,gt)
    area=(torch.maximum(p[:,2:],gt[:,2:])-torch.minimum(p[:,:2],gt[:,:2])).prod(-1)
    giou=((1.-iou+(1.-union/area.clamp_min(1.e-6)))*weight).sum()/normal
    dist=torch.cat([xy[pi]-gt[:,:2],gt[:,2:]-xy[pi]],-1)/st[pi,None]
    dist=dist.clamp(0,binlogits.size(-1)-1.001)
    left=dist.long();t=dist-left
    log=binlogits[bi,pi].log_softmax(-1)
    ce=-log.gather(2,left[:,:,None]).squeeze(2)*(1.-t)-log.gather(2,(left+1)[:,:,None]).squeeze(2)*t
    df=(ce.mean(1)*weight).sum()/normal
    return torch.stack([cls,giou,df])

def decode(out,geos):
    logits,pred,raw,xy,st=out
    rows=[]
    for i,geo in enumerate(geos):
        x,y=geo.pad_xy;rh,rw=geo.resized_size
        inside=(xy[:,0]>=x)&(xy[:,0]<x+rw)&(xy[:,1]>=y)&(xy[:,1]<y+rh)
        vals,index=(logits[i].sigmoid()*inside[:,None]).flatten().topk(1600)
        loc=index//20;lab=index%20+1
        b=geo.boxes_to_original(pred[i,loc])
        q=raw[i,loc].softmax(-1).topk(2,-1).values.sum(-1).mean(-1)
        z=torch.cat([b,lab[:,None],vals[:,None],q[:,None],st[loc,None]],-1).cpu().numpy()
        ok=(z[:,5]>=.001)&((z[:,2:4]-z[:,:2])>1).all(1)
        z=z[ok]
        rows.append(dict(boxes=z[:,:4].copy(),labels=z[:,4].astype(np.int64),scores=z[:,5].copy(),quality=z[:,6].copy(),stride=z[:,7].copy()))
    return rows

