"""Generate candidate boxes at fine strides on features shared with all three tasks."""
import torch
import numpy as np
from torch.nn import functional as F
from settings import area512
from micro import MicroFCOS
from checkpoint_id import SHA256

def micro_head(student,path):
    device=next(student.parameters()).device
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["base_sha256"]==SHA256
    head=MicroFCOS(student.heads.detection)
    head.load_state_dict(state["state"],strict=True)
    return head.to(device).eval().requires_grad_(False)

def projected(det,feats,factor):
    # Frozen P3 weights on interpolated feature maps. No second view of the input image.
    lat=[op(x) for x,op in zip(feats[1:],det.lateral,strict=True)]
    for i in [1,0]:
        lat[i]=lat[i]+F.interpolate(lat[i+1],scale_factor=2.,mode="nearest")
    hi=F.interpolate(lat[0],scale_factor=factor,mode="bilinear",align_corners=False)
    p=det.smooth[0](hi)
    r=det.box_tower(p)
    return (det.classifier(det.class_tower(p)),F.softplus(det.regressor(r)*det.scales[0])*8/factor,det.center(r))

def proposals(output,geos,topk=1500):
    cls,offsets,centerness=output
    batch,channels,h,w=cls.shape
    assert h==w
    step=512/h
    conf=(cls.float().sigmoid()*centerness.float().sigmoid()).sqrt()
    rows=[]
    for i,geo in enumerate(geos):
        sx,sy=geo.pad_xy;rh,rw=geo.resized_size
        grid=(torch.arange(w,device=cls.device,dtype=torch.float32)+.5)*step
        valid=((grid>=sx)&(grid<sx+rw))[None,:]&((grid>=sy)&(grid<sy+rh))[:,None]
        score=conf[i]*valid.unsqueeze(0)
        vals,idx=torch.topk(score.flatten(),topk)
        c=idx//(h*w);y=idx//w%h;x=idx%w
        xy=torch.stack((x,y),1).float().add_(.5).mul_(step)
        reg=offsets[i,:,y,x].T
        boxes=geo.boxes_to_original(torch.cat((xy-reg[:,:2],xy+reg[:,2:]),dim=1))
        packed=torch.cat((boxes,(c+1)[:,None],vals[:,None]),dim=1).cpu().numpy()
        ok=(packed[:,5]>.005)&((packed[:,2:4]-packed[:,:2])>1).all(1)&(area512(packed[:,:4],geo.original_size)<92**2)
        packed=packed[ok]
        rows.append(dict(boxes=packed[:,:4].copy(),labels=packed[:,4].astype(np.int64),scores=packed[:,5].copy()))
    return rows

