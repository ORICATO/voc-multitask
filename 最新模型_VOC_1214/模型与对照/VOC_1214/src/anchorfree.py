"""Optional FCOS branch with a fine-scale level, fixed positive sets, and a box-quality target."""
import torch
from torch import nn
import torch.nn.functional as F
from dense import conv,overlap

class FineHead(nn.Module):
    strides=(4,8,16,32,64)
    def __init__(self,width=96):
        super().__init__()
        self.lateral=nn.ModuleList([nn.Conv2d(c,width,1) for c in (128,256,512,1024)])
        self.post=nn.ModuleList([conv(width,width) for _ in range(4)])
        self.last=conv(width,width,3,2)
        self.cls=nn.Sequential(conv(width,width),conv(width,width),nn.Conv2d(width,20,3,padding=1))
        self.reg=nn.Sequential(conv(width,width),conv(width,width),nn.Conv2d(width,5,3,padding=1))
        nn.init.constant_(self.cls[-1].bias,-4.595)
        with torch.no_grad():self.reg[-1].bias[4]=-4.
        self.scale=nn.Parameter(torch.ones(5))
    def forward(self,feats):
        lat=[op(f) for op,f in zip(self.lateral,feats)]
        for k in (2,1,0):lat[k]=lat[k]+F.interpolate(lat[k+1],scale_factor=2.,mode='nearest')
        lat=[op(x) for op,x in zip(self.post,lat)]
        lat.append(self.last(lat[-1]))
        classes=[];quality=[];extent=[];coords=[];scale=[]
        for j,(f,s) in enumerate(zip(lat,self.strides)):
            h,w=f.shape[-2:]
            cls=self.cls(f).float().flatten(2).transpose(1,2)
            loc=self.reg(f).float().flatten(2).transpose(1,2)
            classes.append(cls)
            extent.append((loc[...,:4]*self.scale[j]).clamp(-5,3).exp()*(4.*s))
            quality.append(loc[...,4])
            v,u=torch.meshgrid(torch.arange(h,device=f.device,dtype=torch.float32),torch.arange(w,device=f.device,dtype=torch.float32),indexing='ij')
            coords.append((torch.stack([u,v],-1).reshape(-1,2)+.5)*s)
            scale.append(u.new_full((h*w,),s))
        scores=torch.cat(classes,1);q=torch.cat(quality,1)
        p=torch.cat(coords);st=torch.cat(scale)
        e=torch.cat(extent,1)
        boxes=torch.cat([p-e[...,:2],p+e[...,2:]],-1)
        return scores,boxes,q,p,st

@torch.no_grad()
def fixed_set(b,c,xy,st):
    half=(b[:,:,2:]-b[:,:,:2])*.5
    ctr=(b[:,:,2:]+b[:,:,:2])*.5
    delta=(xy[None,None]-ctr[:,:,None]).abs()
    scale=half.amax(-1)[:,:,None]/st
    ok=(scale>=2.)|(st[None,None]==4)
    ok&=(scale<=5.4)|(st[None,None]==64)
    ok&=(delta<half[:,:,None]).all(-1)&(delta.amax(-1)<1.5*st)&(c[:,:,None]>=0)
    # When central regions overlap, assign the smaller instance.
    area=half.prod(-1)[:,:,None].expand_as(ok)
    value,j=torch.where(ok,area,torch.inf).min(1)
    return torch.where(torch.isfinite(value)),j
def fine_loss(out,b,c,v):
    cls,pred,q,xy,st=out
    (bi,i),which=fixed_set(b,c,xy,st)
    j=which[bi,i]
    gt=b[bi,j]
    target=torch.zeros_like(cls);target[bi,i,c[bi,j]]=1.
    err=(target-cls.sigmoid()).square()
    x,y=xy.long().unbind(1)
    weight=(.75-.5*target)*err*v[:,y,x,None]
    ce=(F.binary_cross_entropy_with_logits(cls,target,reduction='none')*weight).sum()/max(1,len(i))
    p=pred[bi,i]
    iou,union=overlap(p,gt)
    area=(torch.maximum(p[:,2:],gt[:,2:])-torch.minimum(p[:,:2],gt[:,:2])).prod(-1)
    giou=(2.-iou-union/area.clamp_min(1.e-6))
    lo,hi=xy[i]-gt[:,:2],gt[:,2:]-xy[i]
    center=(torch.minimum(lo,hi)/torch.maximum(lo,hi).clamp_min(.01)).prod(-1).clamp(0,1).sqrt()
    reg=(giou*center).sum()/center.sum().clamp_min(1.)
    quality=torch.zeros_like(q)
    quality[bi,i]=(iou.detach().clamp(0,1)*.8+.2)*center.sqrt()
    weights=torch.where(quality>0,1.,.35*q.sigmoid().square())*v[:,y,x]
    obj=(F.binary_cross_entropy_with_logits(q,quality,reduction='none')*weights).sum()/max(1,len(i))
    return torch.stack([ce,reg,obj])
