"""Region verification, distributional boundary alignment and local mask branch."""
import torch
from torch import nn
import torch.nn.functional as F
from dense import conv,overlap

class Regions(nn.Module):
    size=24
    context=1.80
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList([conv(cin,cout,1) for cin,cout in zip((128,256,512,1024),(32,48,64,64))])
        u=(torch.arange(self.size,dtype=torch.float32)+.5)/self.size-.5
        yy,xx=torch.meshgrid(u,u,indexing='ij')
        self.register_buffer('uv',torch.stack([xx,yy],-1))
        self.register_buffer('axis',u[:self.size//2]*self.context+.5)
        self.mix=nn.Sequential(conv(210,112,1),conv(112,96),conv(96,64))
        self.reduce=nn.Sequential(conv(64,80,3,2),conv(80,96,3,2),conv(96,96,3,2),nn.Flatten())
        self.quality=nn.Sequential(nn.Linear(864,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.1),nn.Linear(192,4))
        self.classify=nn.Sequential(nn.Linear(864+208,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.15),nn.Linear(384,21))
        self.edges=nn.Sequential(nn.Conv1d(128,96,3,padding=1,bias=False),nn.GroupNorm(12,96),nn.SiLU(),
                                 nn.Conv1d(96,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,1,1))
        self.mask=nn.Sequential(conv(64,48),nn.Conv2d(48,1,1))
    def forward(self,feats,boxes):
        """Positions in [0,1] on canvas. Sample every level at the same image locations."""
        b,n,_=boxes.shape;s=self.size
        center=(boxes[:,:,:2]+boxes[:,:,2:])*.5
        wh=(boxes[:,:,2:]-boxes[:,:,:2]).clamp_min(.002)
        grid=(center[:,:,None,None]+self.uv*self.context*wh[:,:,None,None])*2.-1.
        samples=[]
        for op,f in zip(self.proj,feats):
            z=op(f)
            u=F.grid_sample(z.float(),grid.reshape(b,n*s,s,2),align_corners=False)
            samples.append(u.reshape(b,-1,n,s,s).transpose(1,2).reshape(b*n,-1,s,s))
        feat=torch.cat(samples,1)
        mid=self.mix(torch.cat([feat,self.uv.permute(2,0,1).expand(b*n,-1,-1,-1)],1))
        tip=self.reduce(mid)
        cls=self.classify(torch.cat([tip,feat[:,:,6:18,6:18].mean((2,3))],1)).float()
        quality=self.quality(tip).float()
        local=self.mask(mid)[:,0].float()
        fx=torch.cat([mid.amax(2),mid.mean(2)],1)
        fy=torch.cat([mid.amax(3),mid.mean(3)],1)
        sides=self.edges(torch.cat([fx,fy,fx.flip(-1),fy.flip(-1)])).float().view(4,b*n,s).transpose(0,1)[:,:,:s//2]
        offsets=(sides.softmax(-1)*self.axis).sum(-1)
        return cls,quality,local,offsets,sides,grid
    def losses(self,feats,boxes,truth,mask):
        cls,q,local,offset,logits,grid=self(feats,boxes)
        iou,cat,delta=truth
        iou=iou.flatten();cat=cat.flatten();delta=delta.reshape(-1,4)
        gt=delta.clamp(-.36,.41)
        pdf=(-(gt[:,:,None]-self.axis).square()/(2*.047**2)).softmax(-1)
        ok=(iou[:,None]>=.25)&(delta.abs()<.54)
        dfl=-(pdf*logits.log_softmax(-1)).sum(-1)
        reg=F.smooth_l1_loss(offset,gt,reduction='none',beta=.035)
        edge=((dfl+10.*reg)*ok).sum()/ok.sum().clamp_min(1.)
        qt=torch.stack([iou,(iou>=.3).float(),(iou>=.5).float(),(iou>=.75).float()],-1)
        quality=F.binary_cross_entropy_with_logits(q,qt)
        target=torch.where(iou>=.45,cat+1,0)
        use=((iou>=.45)|(iou<.28)).float()
        c=F.cross_entropy(cls,target,reduction='none',label_smoothing=.01)
        category=(c*use).sum()/use.sum().clamp_min(1.)
        b,n,s,_,_=grid.shape
        y=F.grid_sample(mask[:,None].float(),grid.reshape(b,n*s,s,2),mode='nearest',align_corners=False).view(b*n,s,s)
        valid=(grid.abs()<1.).all(-1).view(b*n,s,s)&(y!=255)&(iou[:,None,None]>.4)
        m=(y==(cat[:,None,None]+1)).float()
        mask_bce=F.binary_cross_entropy_with_logits(local,m,reduction='none')
        seg=(mask_bce*valid).sum()/valid.sum().clamp_min(1.)
        pred=local.sigmoid()*valid
        hit=(m*pred).sum((1,2))
        area=(m*valid).sum((1,2))
        dice=(1.-(2.*hit+1.)/(area+pred.sum((1,2))+1.))
        seg=seg+.6*(dice*(area>=5)).sum()/(area>=5).sum().clamp_min(1)
        return torch.stack([edge,quality,category,seg])

@torch.no_grad()
def proposals(d,boxes,cats,side,n=16):
    """Mix perturbed targets with true dense detections, duplicates and hard negatives."""
    b=len(cats);dev=cats.device;bi=torch.arange(b,device=dev)[:,None]
    count=(cats>=0).sum(1,keepdim=True).clamp_min(1)
    ind=(torch.arange(n,device=dev)[None,:]+(torch.rand((b,1),device=dev)*count).long())%count
    gt=boxes[bi,ind]/side
    w=(gt[:,:,2:]-gt[:,:,:2]).clamp_min(.012)
    ctr=.5*(gt[:,:,:2]+gt[:,:,2:])
    amount=.04+torch.rand((b,n,1),device=dev).square()*.40
    mid=ctr+amount*torch.randn_like(ctr).clamp(-2,2)*w
    span=w*torch.exp((amount*torch.randn_like(w)).clamp(-.8,.8))
    jitter=torch.cat([mid-span*.5,mid+span*.5],-1).clamp(0,1)
    # Downweight the influence of a single peak by sampling across proposal ranks.
    score=d[0].amax(-1)
    top=score.topk(100,-1).indices
    loc=(torch.rand((b,n//2),device=dev).square()*100.).long()
    anchor=top.gather(1,loc)
    raw=(d[1][bi,anchor]/side).clamp(0,1)
    jitter[:,:n//2]=raw
    lo=jitter[:,:,:2].clamp(max=.992)
    hi=torch.maximum(jitter[:,:,2:],lo+.008)
    rois=torch.cat([lo,hi],-1)
    all_gt=boxes/side
    match,_=overlap(rois[:,:,None],all_gt[:,None])
    quality,idx=(match*(cats[:,None]>=0)).max(-1)
    cat=cats[bi,idx].clamp_min(0)
    target=all_gt[bi,idx]
    delta=(target-rois)/torch.cat([hi-lo,lo-hi],-1)
    return rois,(quality,cat,delta)
