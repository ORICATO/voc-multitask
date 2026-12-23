"""One shared feature pyramid, single-pass region classification and box alignment."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from edge_input import selected
from settings import area512

SIDE=24
CONTEXT=1.65

def project(a,b):
    return nn.Sequential(nn.Conv2d(a,b,1,bias=False),nn.GroupNorm(8,b),nn.SiLU())
def spatial(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=stride,padding=1,bias=False),nn.GroupNorm(8,b),nn.SiLU())

class RegionHead(nn.Module):
    """Use fractional original-image ROIs and existing C2..C5 activations. Boxes are xyxy with exclusive high edge."""
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([project(k,n) for k,n in zip([128,256,512,1024],[24,32,40,32])])
        u=(torch.arange(SIDE,dtype=torch.float32)+.5)/SIDE
        y,x=torch.meshgrid(u,u,indexing="ij")
        self.register_buffer("uv",torch.stack([x,y],-1))
        self.mix=nn.Sequential(spatial(130,64),spatial(64,48),spatial(48,48))
        self.channels=nn.Sequential(spatial(48,64,2),spatial(64,64,2),spatial(64,64,2),nn.Flatten())
        self.quality=nn.Sequential(nn.Linear(64*3*3,128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,4))
        self.category=nn.Sequential(nn.Linear(64*3*3+128,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.12),nn.Linear(256,21))
        self.side=nn.Sequential(nn.Conv1d(96,64,3,padding=1,bias=False),nn.GroupNorm(8,64),nn.SiLU(),
                                nn.Conv1d(64,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,1,1))
        self.register_buffer("bins",(torch.arange(SIDE//2,dtype=torch.float32)+.5)/SIDE*CONTEXT-(CONTEXT-1.)*.5)

    def forward(self,feats,boxes):
        # Boxes are normalized to canvas dimensions. Concatenate ROI grids along y for a single sampler per level.
        b,n,_=boxes.shape
        center=(boxes[:,:,:2]+boxes[:,:,2:])*.5
        wh=(boxes[:,:,2:]-boxes[:,:,:2]).clamp_min(.001)
        uv=self.uv-.5
        grid=(center[:,:,None,None]+uv*(CONTEXT*wh[:,:,None,None]))*2-1
        grid=grid.view(b,n*SIDE,SIDE,2)
        samples=[]
        for op,f in zip(self.proj,feats,strict=True):
            z=op(f)
            sample=F.grid_sample(z.float(),grid,mode='bilinear',padding_mode='zeros',align_corners=False)
            samples.append(sample.view(b,-1,n,SIDE,SIDE).transpose(1,2).reshape(b*n,-1,SIDE,SIDE))
        allf=torch.cat(samples,1)
        mix=self.mix(torch.cat([allf,uv.permute(2,0,1).expand(b*n,-1,-1,-1)],1))
        tip=self.channels(mix)
        quality=self.quality(tip).float()
        local=allf[:,:,6:-6,6:-6].mean((2,3))
        category=self.category(torch.cat([tip,local],1)).float()
        xx=torch.cat([mix.mean(-2),mix.amax(-2)],1)
        yy=torch.cat([mix.mean(-1),mix.amax(-1)],1)
        pooled=torch.cat([xx,yy,xx.flip(-1),yy.flip(-1)])
        logits=self.side(pooled).float().view(4,b*n,SIDE).transpose(0,1)[:,:,:SIDE//2]
        offsets=(logits.softmax(-1)*self.bins).sum(-1)
        return category,quality,logits,offsets

    def losses(self,feats,boxes,truth):
        category,q,logits,offsets=self(feats,boxes)
        targets=truth.reshape(-1,6)
        c=targets[:,0].long()
        y=targets[:,1];delta=targets[:,2:]
        gt=delta.clamp(-.29,.435)
        pdf=(-(gt[:,:,None]-self.bins).square()/(2*.048**2)).softmax(-1)
        use=(y>=.28).float()[:,None]*(delta.abs()<.55)
        ce=-(pdf*logits.log_softmax(-1)).sum(-1)
        l1=F.smooth_l1_loss(offsets,gt,reduction="none",beta=.03)
        edge=((ce+9*l1)*use).sum()/use.sum().clamp_min(1.)
        quality=F.binary_cross_entropy_with_logits(q,torch.stack([y,(y>=.3).float(),(y>=.5).float(),(y>=.75).float()],-1))
        weights=((y>=.45)|(y<.25)).float()
        cls=F.cross_entropy(category,torch.where(y>=.45,c,0),label_smoothing=.02,reduction="none")
        cls=(cls*weights).sum()/weights.sum().clamp_min(1.)
        return torch.stack([edge,quality,cls])

def coords(b,g):
    h,w=g.original_size
    rh,rw=g.resized_size
    x,y=g.pad_xy
    return ((b*np.array([rw/w,rh/h]*2)+np.array([x,y]*2))/g.canvas_size[0]).astype(np.float32)

@torch.inference_mode()
def region_predictions(net,features,ds,geos):
    indices=[d["index"] if "index" in d else selected(d) for d in ds]
    maxn=max(1,max(map(len,indices)))
    arr=np.zeros((len(ds),maxn,4),dtype=np.float32)
    for i,(d,ix,g) in enumerate(zip(ds,indices,geos,strict=True)):
        arr[i,:len(ix)]=coords(d["boxes"][ix],g)
    cat,q,_,offsets=net(features,torch.from_numpy(arr).to(features[0].device))
    out=[]
    for i,(d,ix) in enumerate(zip(ds,indices)):
        sl=slice(i*maxn,i*maxn+len(ix))
        b=d["boxes"][ix]
        delta=offsets[sl].clamp(-.27,.27).cpu().numpy()
        h,w=d["shape"]
        wh=np.maximum(1,b[:,2:]-b[:,:2])
        fixed=(b+delta*np.column_stack((wh,-wh))).clip(0,[w,h,w,h]).astype(np.float32)
        out.append(dict(index=ix,corrected=fixed,category=cat[sl].softmax(1).cpu().numpy(),quality=q[sl].sigmoid().cpu().numpy()))
    return out

