"""An auxiliary multi-resolution semantic decoder trained only on training masks."""
import torch
from torch.nn import functional as F
from torch import nn

def block(cin,cout,k=3,d=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,dilation=d,padding=d*(k//2),bias=False),nn.GroupNorm(8,cout),nn.SiLU())

class PixelHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList(block(c,80,1) for c in [128,256,512,1024])
        self.zoom=nn.ModuleList([block(160,80) for _ in range(3)])
        self.scene=nn.Sequential(block(80,80),nn.Dropout2d(.15))
        self.mix=nn.Sequential(block(160,80),block(80,64),nn.Dropout2d(.08),nn.Conv2d(64,21,1))
        self.stage3=nn.Conv2d(80,21,1)
    def forward(self,feats):
        lat=[p(f) for p,f in zip(self.proj,feats,strict=True)]
        x=self.scene(lat[-1]);coarse=None
        for i in [2,1,0]:
            up=F.interpolate(x,size=lat[i].shape[-2:],mode="bilinear",align_corners=False)
            x=self.zoom[i](torch.cat([lat[i],up],1))
            if i==1:coarse=self.stage3(x)
        return self.mix(torch.cat([x,lat[0]],dim=1)).float(),coarse.float()

def loss(fine,coarse,y,weights):
    size=fine.shape[-2:]
    y=F.interpolate(y[:,None].float(),size=size,mode="nearest-exact")[:,0].long()
    b,c,h,w=fine.shape
    valid=y!=255
    ysafe=y.masked_fill(~valid,0)
    pixel=F.cross_entropy(fine,y,weight=weights,ignore_index=255)
    target=F.one_hot(ysafe,21).permute(0,3,1,2).float()*valid[:,None]
    p=fine.softmax(1)*valid[:,None]
    mass=target.sum((2,3))
    present=(mass>=4).float()
    dice=1-(2*(p*target).sum((2,3))+1)/(mass+p.sum((2,3))+1)
    region=(dice*present).sum()/present.sum().clamp_min(1.)
    coarse=F.interpolate(coarse,size=size,mode="bilinear",align_corners=False)
    aux=F.cross_entropy(coarse,y,weight=weights,ignore_index=255)
    return torch.stack([pixel,region,aux])

