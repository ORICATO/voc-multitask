"""Conditional masks on aligned features of regions, using no crop of the RGB image at inference."""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from settings import area512
from roi import coords
from val_metrics import overlaps
from suppression import select_boxes
R=48
PAD=1.30
def block(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride=stride,padding=k//2,bias=False),nn.GroupNorm(8,b),nn.SiLU())
class FocusHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([block(c,w,1) for c,w in zip([128,256,512,1024],[24,32,40,40])])
        p=(torch.arange(R).float()+.5)/R-.5
        yy,xx=torch.meshgrid(p,p,indexing="ij")
        self.register_buffer("xy",torch.stack([xx,yy],-1))
        self.embedding=nn.Embedding(21,16)
        self.low=nn.Sequential(block(154,64),block(64,48))
        self.mid=nn.Sequential(block(48,80,3,2),block(80,80),nn.Dropout2d(.08),block(80,64))
        self.mask=nn.Sequential(block(112,48),block(48,32),nn.Conv2d(32,1,1))
        self.quality=nn.Sequential(block(64,64,3,2),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),
            nn.Linear(576,96),nn.SiLU(),nn.Dropout(.10),nn.Linear(96,2))
    def forward(self,feats,boxes,cls):
        b,n,_=boxes.shape
        xy=self.xy
        center=(boxes[:,:,:2]+boxes[:,:,2:])*.5
        extent=(boxes[:,:,2:]-boxes[:,:,:2]).clamp_min(.001)*PAD
        grid=((center[:,:,None,None]+extent[:,:,None,None]*xy)*2-1).view(b,n*R,R,2)
        captured=[]
        for layer,f in zip(self.proj,feats,strict=True):
            z=layer(f)
            region=F.grid_sample(z.float(),grid,mode="bilinear",padding_mode="zeros",align_corners=False)
            captured.append(region.view(b,-1,n,R,R).transpose(1,2).reshape(b*n,-1,R,R))
        emb=self.embedding(cls.reshape(-1))[:,:,None,None].expand(-1,-1,R,R)
        patches=torch.cat([*captured,emb,xy.permute(2,0,1).expand(b*n,-1,-1,-1)],1)
        low=self.low(patches)
        mid=self.mid(low)
        mask=self.mask(torch.cat([low,F.interpolate(mid,size=(R,R),mode="bilinear",align_corners=False)],1)).float()
        score=self.quality(mid).float()
        return mask.reshape(b,n,R,R),score.reshape(b,n,2),grid
    def loss(self,feats,boxes,cls,mask,overlap):
        b,n,_=boxes.shape
        output,scores,grid=self(feats,boxes,cls)
        target=F.grid_sample(mask[:,None].float(),grid,mode="nearest",padding_mode="zeros",align_corners=False).view(b,n,R,R)
        valid=(target!=255)&(grid.abs().amax(-1).view(b,n,R,R)<1)
        pos=target==cls[:,:,None,None]
        prob=output.sigmoid()
        ce=F.binary_cross_entropy_with_logits(output,pos.float(),reduction="none")
        ce=(ce*valid).sum()/valid.sum().clamp_min(1)
        points=pos.sum((2,3))
        mass=(prob*valid).sum((2,3))
        tp=(prob*valid*pos).sum((2,3))
        present=(points>=5).float()
        dice=((1.-(2.*tp+1.)/(mass+points+1.))*present).sum()/present.sum().clamp_min(1)
        quality=F.binary_cross_entropy_with_logits(scores,torch.stack([overlap,(overlap>=.5).float()],2))
        return torch.stack([ce,dice,quality])

def regions(ref,dense,max_count=16):
    # Cover high-score S+ predictions plus previously missed proposals. Keep low-score proposals out.
    shape=ref['shape']
    b=np.concatenate([ref['boxes'],dense['boxes']])
    l=np.concatenate([ref['labels'],dense['labels']])
    s=np.concatenate([ref['scores'],dense["scores"]*.80])
    ix=np.flatnonzero((area512(b,shape)>48**2)&(s>.055))
    ix=ix[select_boxes(b[ix],s[ix],l[ix],.65,limit=max_count)[0]]
    return dict(boxes=b[ix],labels=l[ix],scores=s[ix],idx=ix)
@torch.inference_mode()
def focus_predict(model,features,refs,ds,geos,*,resident=False):
    device=features[0].device
    rois=[regions(r,d) for r,d in zip(refs,ds)]
    n=max(1,max(len(r["boxes"]) for r in rois))
    b=np.zeros((len(rois),n,4),np.float32);c=np.zeros((len(rois),n),int)
    for i,(r,g) in enumerate(zip(rois,geos)):
        b[i,:len(r['boxes'])]=coords(r["boxes"],g)
        c[i,:len(r['labels'])]=r["labels"]
    masks,scores,_=model(features,torch.from_numpy(b).to(device),torch.from_numpy(c).to(device))
    for j,r in enumerate(rois):
        local=masks[j,:len(r['boxes'])]
        r.update(mask_logits=local if resident else local.cpu().numpy(),quality=scores[j,:len(r['boxes'])].sigmoid().cpu().numpy())
    return rois

def render(roi,z,*,positive_only=False):
    # Regions map back to their own semantic channel with soft taper outside the predicted box.
    ch,h,w=z.shape;device=z.device
    b=roi["boxes"]
    white=z.new_zeros((ch-1,h,w))
    if not positive_only:negative=white.clone();cover=white.clone()
    logits=torch.as_tensor(roi["mask_logits"],device=device)
    for j,(box,c,s,q) in enumerate(zip(b,roi["labels"],roi["scores"],roi["quality"])):
        x0,y0,x1,y1=map(float,box)
        wid=max(1,x1-x0);hei=max(1,y1-y0);cx=(x1+x0)*.5;cy=(y1+y0)*.5
        xx=max(0,int(np.floor(cx-PAD*wid*.5)));xe=min(w,int(np.ceil(cx+PAD*wid*.5)))
        yy=max(0,int(np.floor(cy-PAD*hei*.5)));ye=min(h,int(np.ceil(cy+PAD*hei*.5)))
        if xe<=xx or ye<=yy:continue
        row=(torch.arange(yy,ye,device=device)+.5-cy)/(PAD*hei*.5)
        col=(torch.arange(xx,xe,device=device)+.5-cx)/(PAD*wid*.5)
        v,u=torch.meshgrid(row,col,indexing="ij")
        grid=torch.stack([u,v],-1).unsqueeze(0)
        val=F.grid_sample(logits[j][None,None],grid,mode="bilinear",align_corners=False)[0,0]
        weight=(1-torch.maximum(v.abs(),u.abs())).mul(5).clamp(0,1)
        strength=float(np.sqrt(s*q[0]))
        signal=(val/5.).tanh()
        loc=(c-1,slice(yy,ye),slice(xx,xe))
        white[loc]=torch.maximum(white[loc],weight*signal*strength)
        if not positive_only:
            negative[loc]=torch.maximum(negative[loc],weight*(-signal)*strength)
            cover[loc]=torch.maximum(cover[loc],weight*strength)
    if positive_only:return white,None,None
    return white,negative*(white==0),cover

