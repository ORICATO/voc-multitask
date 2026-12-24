"""Frozen COCO RT-DETRv2 feature targets on the identical augmented training view only."""
import os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from protocol import WORK,sha
from teacher_rt.src.nn.backbone.presnet import PResNet
from teacher_rt.src.zoo.rtdetr.hybrid_encoder import HybridEncoder

RT_FILE='rtdetrv2_r50vd_6x_coco_ema.pth'
RT_SHA='a1f30829515a5096702dbf2ab2e06b5b0c7c6cd96234c257d9862abe45f03641'
RT_URL='https://github.com/lyuwenyu/storage/releases/download/v0.1/'+RT_FILE
class RTFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=PResNet(50,variant='d',return_idx=[1,2,3],freeze_norm=True,pretrained=False)
        self.encoder=HybridEncoder(eval_spatial_size=None)
        file=Path(os.environ.get('RT_WEIGHTS',WORK/RT_FILE))
        if sha(file)!=RT_SHA:raise ValueError('Incorrect official COCO teacher')
        raw=torch.load(file,map_location='cpu',weights_only=True,mmap=True)['ema']['module']
        body={k:v for k,v in raw.items() if k.startswith(('backbone.','encoder.'))}
        self.load_state_dict(body,strict=True)
        self.requires_grad_(False).eval()
        self.source=dict(sha=RT_SHA,url=RT_URL,tensors=len(body),blocks=['backbone','encoder'])
    @torch.no_grad()
    def forward(self,x):
        rgb=x*x.new_tensor([.229,.224,.225])[None,:,None,None]+x.new_tensor([.485,.456,.406])[None,:,None,None]
        return self.encoder(self.backbone(rgb.clamp(0,1)))
class Match(nn.Module):
    def __init__(self,detector,width):
        super().__init__()
        self.project=nn.ModuleList([nn.Conv2d(width,256,1,bias=False) for _ in range(3)])
        self.values=[]
        for layer in detector.merge:
            layer.register_forward_hook(self.capture)
    def capture(self,m,args,out):
        self.values.append(out)
    def forward(self,guides,valid):
        assert len(self.values)==len(guides)==3
        losses=[]
        for projection,value,guide in zip(self.project,self.values,guides):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=value.is_cuda):
                feat=projection(value).float()
            assert feat.shape==guide.shape
            mask=F.avg_pool2d(valid[:,None].float(),valid.size(1)//feat.size(2))
            n=mask.sum((2,3),keepdim=True).clamp_min(1.)
            def norm(x):
                x=x-(x*mask).sum((2,3),keepdim=True)/n
                return x*torch.rsqrt((x.square()*mask).sum((2,3),keepdim=True)/n+1.e-5)
            corr=(norm(feat)*norm(guide.float())*mask).sum((2,3))/n[:,:,0,0]
            losses.append(1.-corr.mean())
        self.values.clear()
        return .40*losses[0]+.35*losses[1]+.25*losses[2]
if __name__=='__main__':
    torch.set_num_threads(3)
    t=RTFeatures()
    print(t.source)
    for s in [448,512,576]:
        with torch.no_grad():g=t(torch.randn((1,3,s,s)))
        print(s,[list(x.shape) for x in g],all(torch.isfinite(x).all() for x in g))
