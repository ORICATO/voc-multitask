"""Strictly import the Meta ImageNet EMA checkpoint. Discard its 1000-class head."""
from pathlib import Path
import torch
from torch import nn
import timm
from timm.models.convnext import checkpoint_filter_fn
from protocol import WORK,ROOT,sha,TIMM_SHA,save

FILE='convnextv2_base_22k_224_ema.pt'
SHA='dd7a88d111c8af2295cb744f5bba888eca26759984b1cac81804ef876807ce17'
URL='https://dl.fbaipublicfiles.com/convnext/convnextv2/im22k/'+FILE
ARCH='convnextv2_base.fcmae_ft_in22k_in1k'
class Backbone(nn.Module):
    def __init__(self,pretrain=True,drop_path=0.1):
        super().__init__()
        net=timm.create_model(ARCH,pretrained=False,num_classes=1000,drop_path_rate=drop_path)
        if pretrain:
            path=WORK/FILE
            if sha(path)!=SHA:raise ValueError("Wrong official checkpoint")
            raw=torch.load(path,map_location='cpu',weights_only=True)
            params=checkpoint_filter_fn(raw,net)
            net.load_state_dict(params,strict=True)
            assert all(torch.equal(t,params[k]) for k,t in net.state_dict().items())
        self.stem=net.stem
        self.stages=net.stages
    def forward(self,x):
        x=self.stem(x)
        out=[]
        for s in self.stages:
            x=s(x);out.append(x)
        return out
if __name__=='__main__':
    torch.set_num_threads(3)
    b=Backbone().eval()
    meta=dict(file=FILE,url=URL,sha256=SHA,timm=timm.__version__,arch=ARCH,
              backbone_tensors=len(b.state_dict()),parameters=sum(p.numel() for p in b.parameters()),
              strict=True,discarded=['head.norm','head.fc'])
    for file in ('init.safetensors','reference.safetensors'):
        if (WORK/file).exists():
            from safetensors.torch import load_file
            assert sha(WORK/file)==TIMM_SHA
            weights=load_file(str(WORK/file))
            equal=[k for k,t in b.state_dict().items() if k in weights and torch.equal(t,weights[k])]
            meta.update(reference_sha256=TIMM_SHA,reference_equal_tensors=len(equal))
            assert len(equal)==len(b.state_dict())
            break
    with torch.inference_mode():
        meta['stages']=[list(y.shape) for y in b.cuda()(torch.zeros(1,3,512,512,device='cuda'))]
    save(ROOT/'splits/initialization.json',meta)
    print(meta)
