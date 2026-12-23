"""Spatial corrections to S. Compute shared maps once per image during development."""
import numpy as np
import torch
from torch.nn import functional as F
from settings import area512

def blur(v,radius):
    # Separable box filter with correct normalization at the image edges.
    d=2*radius+1
    v=F.avg_pool2d(v,(1,d),stride=1,padding=(0,radius),count_include_pad=False)
    return F.avg_pool2d(v,(d,1),stride=1,padding=(radius,0),count_include_pad=False)

def guided(image,probs,r=5,eps=.003):
    # Multichannel guidance by averaging scalar guided filters on each colour channel.
    per=blur(probs,r)
    mu=blur(image,r)
    var=(blur(image*image,r)-mu.square()).clamp_min(0)
    out=0.
    for j in range(3):
        a=(blur(image[j]*probs,r)-mu[j]*per)/(var[j]+eps)
        b=per-a*mu[j]
        out=out+blur(a,r)*image[j]+blur(b,r)
    return out/3.

def large_support(d,device):
    h,w=map(int,d["shape"])
    keep=(area512(d["boxes"],d["shape"])>=64**2)&(d["scores"]>=.12)
    strength=torch.zeros((20,h,w),device=device)
    for box,l,s in zip(d["boxes"][keep],d["labels"][keep],d["scores"][keep]):
        x0,y0,x1,y1=np.rint(box).astype(int)
        x0=max(x0,0);y0=max(y0,0);x1=min(w,x1);y1=min(h,y1)
        if x1<=x0 or y1<=y0:continue
        region=strength[l-1,y0:y1,x0:x1]
        region.clamp_min_(float(s))
    return strength

class Maps:
    def __init__(self,d,logits,rgb):
        self.logits=logits
        self.rgb=rgb
        self.d=d;device=logits.device
        self.conf=torch.as_tensor(d["class_probabilities"],dtype=torch.float32,device=device).clamp(0,1)
        self.present=torch.as_tensor(d["class_present"],dtype=torch.float32,device=device)
        self.cache={}
    def feature(self,name):
        if name not in self.cache:self.cache[name]=self.build(name)
        return self.cache[name]
    def build(self,name):
        z=self.logits
        if name=="support":return large_support(self.d,z.device)
        if name=="prior":return (self.conf-.5)[:,None,None]*2.
        if name=="absence":return -(1.-self.conf[:,None,None])**2
        if name=="flag":return (self.present[:,None,None]-.5)*2.
        if name=="presence":return (self.conf[:,None,None]**.5)
        if name=="inside":return self.feature("support")*self.conf[:,None,None].sqrt()
        if name=="outside":
            box=self.feature("support")
            return -torch.relu(box.amax((1,2),keepdim=True)-box)
        if name=="softout":
            # A taper around rectangle edges is less sensitive to coordinate errors.
            box=self.feature("support")
            lo=F.interpolate(box[None],(96,96),mode='bilinear',align_corners=False)[0]
            cover=F.max_pool2d(lo,5,stride=1,padding=2)
            scaled=F.interpolate(blur(cover,2)[None],size=z.shape[-2:],mode="bilinear",align_corners=False)[0]
            return -torch.relu(box.amax((1,2),keepdim=True)-scaled)
        if name=="faint":
            # Contextual support for objects the image classifier is uncertain about.
            score=self.conf[:,None,None]
            image=torch.as_tensor(self.d["image"],device=z.device)[:,None,None]
            return self.feature("support").sqrt()*(1.-image)*score.sqrt()
        if name=="unseen":
            return (1-self.conf[:,None,None])*self.feature("support").sqrt()
        if name=="contrast":
            return self.feature("support")*(.55-self.conf[:,None,None])*2.
        if name=="area":
            # Broadcast only a per-image confidence correction, without fitting per-class biases.
            share=torch.as_tensor(np.bincount(self.d["mask"].ravel(),minlength=21)[1:]/self.d["mask"].size,
                                  device=z.device,dtype=z.dtype)
            return (.5-(share/.20).clamp(0,1).sqrt())[:,None,None]
        if name=="adaptive":
            box=self.feature("support")
            fg=(z.argmax(0)[None]==torch.arange(1,21,device=z.device)[:,None,None])
            fraction=(box*fg).sum((1,2),keepdim=True)/box.sum((1,2),keepdim=True).clamp_min(1.)
            return box*(1.-fraction).clamp_min(0)*self.conf[:,None,None].sqrt()
        if name in ("local","smooth","guide","coherence","edge"):
            # Work at half resolution, reproject the correction only.
            lo=F.interpolate(z[None],scale_factor=.5,mode="bilinear",align_corners=False)[0]
            probs=(lo/2.).softmax(0)
            if name in ("guide","edge"):
                color=F.interpolate(self.rgb[None],size=lo.shape[-2:],mode="bilinear",align_corners=False)[0]
                delta=guided(color,probs,5 if name=="guide" else 10)-probs
            else:
                radius=5 if name=="local" else 12
                delta=blur(probs,radius)
                if name=="smooth":delta-=probs
            delta=delta[1:]-delta[:1]
            return F.interpolate(delta[None],size=z.shape[-2:],mode="bilinear",align_corners=False)[0]
        if name=="global":return 1.
        raise KeyError(name)
    def predict(self,spec):
        if not spec:return self.logits.argmax(0)
        z=self.logits.clone()
        for k,w in spec.items():
            if w:z[1:].add_(self.feature(k),alpha=w)
        return z.argmax(0)

