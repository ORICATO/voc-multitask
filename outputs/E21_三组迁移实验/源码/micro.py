"""A stride-four extension sharing the four E21 feature maps."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from voc_kd_inputs.voc_heads.detection import _giou_loss,_centerness

class MicroFCOS(nn.Module):
    stride=4
    def __init__(self,det):
        super().__init__()
        self.lateral=copy.deepcopy(det.lateral)
        self.detail=nn.Conv2d(128,128,1)
        nn.init.zeros_(self.detail.weight);nn.init.zeros_(self.detail.bias)
        self.smooth=copy.deepcopy(det.smooth[0])
        for name in ("class_tower","box_tower","classifier","regressor","center"):
            setattr(self,name,copy.deepcopy(getattr(det,name)))
        self.scale=nn.Parameter(det.scales[0].detach().clone())
        self.requires_grad_(True)

    def forward(self,feats):
        lateral=[op(x) for x,op in zip(feats[1:],self.lateral,strict=True)]
        for i in [1,0]:
            lateral[i]=lateral[i]+F.interpolate(lateral[i+1],scale_factor=2.,mode='nearest')
        fine=self.detail(feats[0])+F.interpolate(lateral[0],scale_factor=2.,mode='bilinear',align_corners=False)
        p=self.smooth(fine)
        cls=self.classifier(self.class_tower(p))
        r=self.box_tower(p)
        box=F.softplus(self.regressor(r).float()*self.scale.float()).clamp_min(1.e-6)*self.stride
        return cls.float(),box,self.center(r).float()

def objectives(output,loc,cat,target,quality=False):
    # Flat point ids. One specific target at a point, no padding positives.
    cls,dist,center=output
    logits=cls.permute(0,2,3,1).reshape(-1,20)
    tgt=torch.zeros_like(logits)
    tgt[loc,cat]=1.
    p=logits.sigmoid()
    error=torch.where(tgt.bool(),1-p,p)
    alpha=.75-.50*tgt
    focal=(F.binary_cross_entropy_with_logits(logits,tgt,reduction="none")*alpha*error.square()).sum()/max(len(loc),16)
    pred=dist.permute(0,2,3,1).reshape(-1,4)[loc]
    centroids=center.reshape(-1)[loc]
    ctr=_centerness(target)
    box=(_giou_loss(pred,target)*ctr).sum()/ctr.sum().clamp_min(1)
    cn=F.binary_cross_entropy_with_logits(centroids,ctr,reduction="sum")/max(1,len(loc))
    if quality:
        # Train centerness as a dense quality target. Negative points provide
        # background evidence even when the class tower fires on a detail.
        l=center.reshape(-1)
        q=torch.zeros_like(l)
        quality_iou=(1-_giou_loss(pred.detach(),target)).clamp(0,1)
        q[loc]=ctr.sqrt()*(.30+.70*quality_iou)
        p=l.sigmoid()
        weights=torch.where(q>0,q,(p**2)*.5)
        cn=(F.binary_cross_entropy_with_logits(l,q,reduction="none")*weights).sum()/max(len(loc),16)
    return torch.stack([focal,box,cn])

