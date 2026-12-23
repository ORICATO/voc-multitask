"""Frozen S forward, plus inputs to optional postprocessors. No labels used in prediction."""
import os,csv,time,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance,ImageOps
import torch
from torch.nn import functional as F
from settings import ROOT,WORK,DATA,ids,check_splits,read,write,digest,image_path,annotation,area512
from detect import load_detector
from cache_study import one_batch,hashed
from inference import preprocess,postprocess
from proposals import proposals
from scale_score import extend
from voc_kd_inputs.voc_heads import ImageGeometry
from voc_kd_inputs.data import MEAN,STD

CHECKPOINT=Path(os.environ.get("S_MODEL",ROOT/"E27C-S.pth"))
S_SHA="177f6dd847bc13526198e11755cada6fcaa6697c3208e4294cdb1d7c920ab914"
def base_net(device):
    if digest(CHECKPOINT)!=S_SHA:raise ValueError("Expected the frozen E27C-S")
    net=load_detector(CHECKPOINT,device)
    return net.eval().requires_grad_(False)

def sample_view(path,seed):
    # Training-only view. Keep the whole scene while changing its position, scale and appearance.
    rng=np.random.default_rng(seed)
    with Image.open(path) as src:im=ImageOps.mirror(src.convert("RGB"))
    w,h=im.size
    ratio=rng.uniform(.64,.99)*512/max(w,h)
    rw,rh=max(1,round(w*ratio)),max(1,round(h*ratio))
    left=int(rng.uniform(.25,.75)*(512-rw));top=int(rng.uniform(.25,.75)*(512-rh))
    im=ImageEnhance.Contrast(im).enhance(rng.uniform(.7,1.25))
    im=ImageEnhance.Color(im).enhance(rng.uniform(.35,1.3))
    im=ImageEnhance.Brightness(im).enhance(rng.uniform(.7,1.25))
    im=im.resize((rw,rh),Image.Resampling.BILINEAR)
    canvas=np.zeros((512,512,3),np.float32)
    canvas[top:top+rh,left:left+rw]=np.asarray(im,np.float32)/255
    return torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1).copy()),ImageGeometry((h,w),(rh,rw),(512,512),(left,top))

@torch.inference_mode()
def frozen(net,batch):
    feat,geos,raw=one_batch(net.student,batch)
    device=feat[0].device
    c=postprocess(raw,{"C":net.base},{},device,capture=True)["C"]["joint"]
    aux=proposals(net.aux(feat),geos)
    results=[]
    for orig,r,a in zip(c,raw,aux,strict=True):
        ref={**orig,"confidence":orig["class_probabilities"],"mask":r["mask"],"p":r["p"],"shape":r["shape"]}
        action=extend(ref,a,r,net.config["method"],net.config["ranking"],net.config["params"])
        results.append({**orig,**action})
    return results,raw,feat

def packed(d,r,training=False):
    idx=np.argsort(-r["scores"],kind="stable")[:1200]
    sample={k:d[k] for k in ("boxes","labels","scores","class_probabilities","class_present","mask")}
    sample.update({f"pool_{k}":r[k][idx] for k in ("scores","labels","boxes","level")})
    sample.update(native=r["mask"],shape=r["shape"],image=r["p"],local=r["local"]["peak"])
    low=F.interpolate(d["refined"][None],(128,128),mode="bilinear",align_corners=False)[0]
    sample["low"]=low.half().cpu().numpy()
    if not training:
        sample.update(logits=r["logits"],cam=r["class_map"].cpu().numpy())
    return sample

def process(split):
    check_splits()
    train=split in ("train","jitter")
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=base_net(device)
    names=ids("train" if train else "validation")
    folder=WORK/split
    folder.mkdir(exist_ok=True,parents=True)
    ref={}
    if not train and (WORK/"refhash.csv").exists():
        with (WORK/"refhash.csv").open(encoding="utf-8-sig") as file:
            ref={r['image_id']:r for r in csv.DictReader(file)}
    t=time.monotonic()
    checks=0
    for start in range(0,len(names),4):
        group=names[start:start+4]
        if all((folder/(s+'.npz')).exists() for s in group):continue
        samples=[preprocess(image_path(s),512) if split!="jitter" else sample_view(image_path(s),4200+start+i) for i,s in enumerate(group)]
        items,raw,_=frozen(net,samples)
        for sid,d,r in zip(group,items,raw,strict=True):
            if ref:
                assert hashed(d,('boxes','labels','scores'))==ref[sid]["S_detection"]
                assert hashed(d,('mask',))==ref[sid]["mask"]
                checks+=1
            pending=folder/(sid+'.pending.npz')
            np.savez(pending,**packed(d,r,train))
            pending.replace(folder/(sid+'.npz'))
        if start%128==0 or start+4>=len(names):
            print(split,start+len(group),'/',len(names),round(time.monotonic()-t,1),'sec',flush=True)
    write(WORK/(split+"_cache.json"),dict(model=S_SHA,images=len(names),current_checks=checks,seconds=time.monotonic()-t))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("splits",nargs="+",choices=["validation","train","jitter"])
    for split in p.parse_args().splits:process(split)

