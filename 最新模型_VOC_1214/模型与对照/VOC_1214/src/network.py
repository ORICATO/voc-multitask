"""Three supervised branches on one ConvNeXt V2. No branch uses another backbone."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from timm.layers import LayerNorm2d
from backbone import Backbone
from dense import DistributionHead,conv,losses

def up(x,ref):
    return F.interpolate(x,size=ref.shape[-2:],mode='bilinear',align_corners=False)

class Presence(nn.Module):
    """Global and local multi-label predictions from C5 and C4."""
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(1024)
        self.fc=nn.Sequential(nn.Dropout(.18),nn.Linear(1024,20))
        self.low=conv(512,128,1)
        self.high=conv(1024,192,1)
        self.map=nn.Sequential(conv(320,192),nn.Dropout2d(.08),nn.Conv2d(192,20,1))
        nn.init.constant_(self.fc[1].bias,-2.0)
        nn.init.constant_(self.map[-1].bias,-2.0)
    def forward(self,feats,valid):
        c4,c5=feats[2:]
        w=F.avg_pool2d(valid[:,None].float(),32)
        token=(c5.float()*w).sum((2,3))/w.sum((2,3)).clamp_min(1.)
        global_score=self.fc(self.norm(token)).float()
        score=self.map(torch.cat([self.low(c4),up(self.high(c5),c4)],1)).float()
        ok=(F.avg_pool2d(valid[:,None].float(),16)>.33)
        count=ok.float().sum((2,3)).clamp_min(1.)
        local=torch.logsumexp(score.masked_fill(~ok,-50.),dim=(2,3))-count.log()
        return global_score,local
class Semantics(nn.Module):
    """Stride-8 context, a stride-4 detail path and coarse auxiliary prediction."""
    def __init__(self):
        super().__init__()
        self.lateral=nn.ModuleList([conv(cin,cout,1) for cin,cout in zip([128,256,512,1024],[48,96,160,192])])
        self.mix=nn.Sequential(conv(448,192,1),conv(192,160))
        self.detail=nn.Sequential(conv(208,112,1),conv(112,96),nn.Dropout2d(.08),nn.Conv2d(96,21,1))
        self.coarse=nn.Sequential(nn.Dropout2d(.1),nn.Conv2d(160,21,1))
    def forward(self,f):
        a,b,c,d=[p(x) for p,x in zip(self.lateral,f)]
        ctx=self.mix(torch.cat([b,up(c,b),up(d,b)],1))
        return self.detail(torch.cat([a,up(ctx,a)],1)).float(),self.coarse(ctx).float()
class Joint(nn.Module):
    def __init__(self,pretrain=True,drop_path=.1,width=128):
        super().__init__()
        self.backbone=Backbone(pretrain,drop_path)
        self.norms=nn.ModuleList([LayerNorm2d(c) for c in (128,256,512,1024)])
        self.cls=Presence()
        self.det=DistributionHead(width)
        self.seg=Semantics()
    def forward(self,x,valid,return_features=False):
        raw=self.backbone(x)
        f=[norm(t) for norm,t in zip(self.norms,raw)]
        out=(self.cls(f,valid),self.det(f),self.seg(f))
        return (out,f) if return_features else out

def semantic_loss(pred,mask):
    hi,lo=pred
    target=mask[:,1::2,1::2].long()
    hi=up(hi,target)
    weights=hi.new_ones(21);weights[0]=.6
    ce=F.cross_entropy(hi,target,weight=weights,ignore_index=255,reduction='sum')
    valid=target!=255
    ce=ce/((valid.sum()-.4*(target==0).sum()).clamp_min(1.))
    coarse=target[:,2::4,2::4]
    aux=F.cross_entropy(lo,coarse,weight=weights,ignore_index=255,reduction='sum')
    aux=aux/(((coarse!=255).sum()-.4*(coarse==0).sum()).clamp_min(1.))
    # Per-image foreground Dice; exclude unlabelled and absent classes.
    p=hi.softmax(1)*valid[:,None]
    t=target.masked_fill(~valid,0)[:,None]
    onehot=torch.zeros_like(p).scatter_(1,t,1.)
    inter=(p*onehot).sum((2,3))[:,1:]
    area=onehot.sum((2,3))[:,1:];den=p.sum((2,3))[:,1:]+area
    ok=(area>=8).float()
    dice=(((1.-(2.*inter+1.)/(den+1.))*ok).sum()/ok.sum().clamp_min(1.))
    return torch.stack([ce,dice,aux])
def task_loss(out,batch,progress,weights):
    _,valid,mask,boxes,cats,labels=batch
    (g,l),d,s=out
    y=(labels>0).float();m=(labels!=0).float()
    def bce(z):
        return (F.binary_cross_entropy_with_logits(z,y,reduction='none')*m).sum()/m.sum().clamp_min(1.)
    cls=.5*(bce(g)+bce(l))
    x0,y0=d[3].long().unbind(-1)
    region=valid[:,y0,x0].bool()
    det=losses(d,boxes,cats,progress,region)
    seg=semantic_loss(s,mask)
    a,b,c=weights
    total=a*cls+b*(det[0]+3.*det[1]+.75*det[2])+c*(seg[0]+.5*seg[1]+.35*seg[2])
    return total,torch.cat([total[None],cls[None],det,seg]).detach()
