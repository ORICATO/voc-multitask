"""Mask logits from multiple foreground prototypes, plus shared local-context classification."""
import torch
from torch import nn
from torch.nn import functional as F
def proj(ci,co,k=1):
    return nn.Sequential(nn.Conv2d(ci,co,k,padding=k//2,bias=False),nn.GroupNorm(8,co),nn.GELU())
class ContextHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([proj(cin,dim) for cin,dim in zip([128,256,512,1024],[32,80,128,128])])
        self.decode=nn.Sequential(proj(336,160,1),proj(160,128,3),nn.Dropout2d(.10))
        self.assemble=nn.Sequential(proj(128+32,128),proj(128,96,3),nn.Conv2d(96,64,1))
        self.basis=nn.Parameter(torch.randn(21*3,64)*.1)
        self.stage=nn.Conv2d(128,21,1)
        self.tags=nn.Sequential(proj(128,96,1),nn.Dropout2d(.18),nn.Conv2d(96,20,1))
    def forward(self,feats,*,fine_only=False):
        lat=[p(x) for p,x in zip(self.proj,feats,strict=True)]
        size=lat[1].shape[-2:]
        joined=torch.cat([lat[1]]+[F.interpolate(f,size=size,mode="bilinear",align_corners=False) for f in lat[2:]],1)
        mid=self.decode(joined)
        if not fine_only:coarse=self.stage(mid).float()
        fine=self.assemble(torch.cat([lat[0],F.interpolate(mid,size=lat[0].shape[-2:],mode="bilinear",align_corners=False)],1))
        # Cosine scores in a shared embedding with three templates per class.
        b,_,h,w=fine.shape
        y=F.conv2d(F.normalize(fine.float(),dim=1),F.normalize(self.basis,dim=1)[:,:,None,None]).float()
        logits=torch.logsumexp(y.reshape(b,21,3,h,w)*24.,dim=2)
        if fine_only:return logits
        return logits,coarse,self.tags(mid).float()

def losses(out,masks,weights):
    fine,coarse,top=out
    y=F.interpolate(masks[:,None].float(),size=fine.shape[-2:],mode="nearest-exact")[:,0].long()
    valid=y!=255
    target=F.one_hot(y.masked_fill(~valid,0),21).permute(0,3,1,2).float()*valid[:,None]
    ce=F.cross_entropy(fine,y,weight=weights,ignore_index=255)
    p=fine.softmax(1)*valid[:,None]
    tp=(p*target).sum((2,3))
    total=target.sum((2,3))
    denominator=tp+.4*(p.sum((2,3))-tp)+.6*(total-tp)
    present=(total>=5).float()
    tv=((1-(tp+1.)/(denominator+1.))*present).sum()/present.sum().clamp_min(1.)
    aux=F.cross_entropy(F.interpolate(coarse,size=y.shape[-2:],mode="bilinear",align_corners=False),y,weight=weights,ignore_index=255)
    # Use only visible content for image-level auxiliary supervision after cropping/CutMix.
    patch=F.max_pool2d(target[:,1:],kernel_size=2,stride=2)
    mask=F.max_pool2d(valid[:,None].float(),2,2)
    clsval=top.masked_fill(mask==0,-40.).flatten(2).topk(6,dim=2).values.mean(2)
    tag=F.binary_cross_entropy_with_logits(clsval,(total[:,1:]>=4).float())
    aux+=.5*tag
    return torch.stack([ce,tv,aux])

