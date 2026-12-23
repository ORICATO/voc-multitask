"""Train-derived context logits, shared class evidence and application of bounded corrections."""
import torch
import numpy as np
from voc_kd_inputs.overall_rules import _restored
def unpack(out,idx,geo):
    # Store only FP32 decoding inputs. Evaluation and deployment use identical transformations.
    return {"fine":out[0][idx],"coarse":out[1][idx],"tag":out[2][idx]}
def logits(d,g):
    return _restored(d["fine"],g)
def probe(d,g):
    v=logits(d,g)
    # Summaries in the visible area. They do not use masks, labels or image IDs.
    fg=v.softmax(0)[1:].flatten(1)
    n=fg.size(1)
    best=fg.topk(max(1,round(.02*n)),dim=1).values
    tag=d["tag"]
    h,w=tag.shape[-2:]
    x,y=g.pad_xy;rh,rw=g.resized_size
    xx=(torch.arange(w,device=v.device)+.5)*512/w
    yy=(torch.arange(h,device=v.device)+.5)*512/h
    keep=((xx>=x)&(xx<x+rw))[None,:]&((yy>=y)&(yy<y+rh))[:,None]
    values=tag[:,keep].flatten(1)
    high=values.topk(min(6,values.size(1)),dim=1).values
    tag_p=high.mean(1).sigmoid() if values.shape[1] else torch.zeros(20,device=v.device)
    return torch.stack([tag_p]+[best[:,:max(1,round(n*f))].mean(1) for f in [.0005,.002,.01,.02]]).cpu().numpy()

def joint_context(base,alt,key):
    if key=="tag":return torch.as_tensor(base["class_probabilities"],device=alt.device,dtype=alt.dtype)
    if key=="equal":return 1.
    if key=="local":return alt.softmax(0)[1:].flatten(1).amax(1)
    if key=="uncertain":return 1.-torch.as_tensor(base["class_probabilities"],device=alt.device,dtype=alt.dtype)
    raise KeyError(key)

def seg_delta(q,mode):
    if mode=="soft":return (q[1:]-q[:1]).div(4.).tanh()*4.
    if mode=="linear":return (q[1:]-q[:1]).clip(-10.,10.)
    if mode=="vote":
        p=(q/2.).softmax(0)
        return (p[1:]-p[:1])*5.
    if mode=="margin":
        return ((q[1:]-q.amax(0)).clamp(-8,0)-(q[:1]-q.amax(0)).clamp(-8,0))
    raise KeyError(mode)
def correct(z,delta,gate,mix,bg):
    r=z.clone()
    gain=(.4+.6*gate[:,None,None]) if isinstance(gate,torch.Tensor) else gate
    r[1:]+=mix*gain*delta
    r[0]+=mix*bg
    return r
def apply_mask(ref,new,base,cfg):
    if not cfg:return ref
    return correct(ref,seg_delta(new,cfg["mode"]),joint_context(base,new,cfg["gate"]),cfg["mix"],cfg["bg"])

