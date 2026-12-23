"""ROI boundary and overlap prediction shared among the 20 foreground classes."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from edge_input import EDGE,MARGIN,selected,patches

def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=stride,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())

class EdgeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu",torch.zeros(26))
        self.register_buffer("sigma",torch.ones(26))
        xy=(torch.arange(EDGE).float()+.5)/EDGE*2.-1
        self.register_buffer("grid",torch.stack([xy.expand(EDGE,EDGE),xy[:,None].expand(EDGE,EDGE)]))
        self.cnn=nn.Sequential(conv(8,24),conv(24,32),conv(32,32),conv(32,32))
        self.side=nn.Sequential(nn.Conv1d(64,48,3,padding=1),nn.GroupNorm(4,48),nn.SiLU(),
                                nn.Conv1d(48,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,1,1))
        self.repr=nn.Sequential(conv(32,48,2),conv(48,48,2),conv(48,48,2),nn.Flatten())
        self.quality=nn.Sequential(nn.Linear(48*4*4+26,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,4))
    def forward(self,im,x):
        z=((x-self.mu)/self.sigma).clamp(-5,5)
        image=torch.cat((im.float()/255.,self.grid.expand(len(x),-1,-1,-1)),1)
        f=self.cnn(image)
        # Separate x/y axes and process left/right via one shared predictor.
        ax=torch.cat([f.mean(-2),f.amax(-2)],1)
        ay=torch.cat([f.mean(-1),f.amax(-1)],1)
        pooled=torch.cat([ax,ay,ax.flip(-1),ay.flip(-1)])
        logits=self.side(pooled).float().view(4,len(x),EDGE).transpose(0,1)[:,:,:EDGE//2]
        q=self.quality(torch.cat([self.repr(f),z],1)).float()
        bins=(torch.arange(EDGE//2,device=x.device)+.5)*((1.+2.*MARGIN)/EDGE)-MARGIN
        return logits,q,(logits.softmax(-1)*bins).sum(-1)
    def loss(self,im,x,delta,y,is_real):
        logits,q,d=self(im,x)
        bins=(torch.arange(EDGE//2,device=x.device)+.5)*((1.+2.*MARGIN)/EDGE)-MARGIN
        gt=delta.clamp(min=float(-.37),max=.46)
        labels=torch.softmax(-.5*((gt[:,:,None]-bins)/.042)**2,-1)
        weight=(y>=.25).float()[:,None]*(1.-.6*(delta-gt).abs().clamp(0,1))
        ce=-(labels*logits.log_softmax(-1)).sum(-1)
        l1=F.smooth_l1_loss(d,gt,beta=.05,reduction="none")
        side=((ce+7*l1)*weight).sum()/weight.sum().clamp_min(1.)
        qtarget=torch.stack([(y>=v).float() for v in (.3,.5,.75)]+[y],1)
        quality=(F.binary_cross_entropy_with_logits(q,qtarget,reduction="none")*(.4+is_real[:,None]*.6)).mean()
        return side,quality

@torch.inference_mode()
def predict_box(model,d):
    ix=selected(d)
    if not len(ix):return dict(index=ix,corrected=np.empty((0,4)),quality=np.empty((0,4)))
    im,x=patches(d,ix)
    device=model.mu.device
    _,q,delta=model(torch.from_numpy(im).to(device),torch.from_numpy(x).to(device))
    b=d["boxes"][ix].astype(np.float32)
    wh=np.maximum(1,b[:,2:]-b[:,:2])
    h,w=d["shape"]
    corrected=(b+delta.cpu().numpy().clip(-.27,.27)*np.column_stack([wh,-wh])).clip(0,[w,h,w,h]).astype(np.float32)
    return dict(index=ix,corrected=corrected,quality=q.sigmoid().cpu().numpy())

