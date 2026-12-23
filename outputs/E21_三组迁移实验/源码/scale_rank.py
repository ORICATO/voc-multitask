"""Calibrate small-box scores with training-only original and scaled multi-image views."""
import argparse,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from calibration_train import fit
from cache_study import one_batch
from cache_raw import setup
from inference import preprocess,postprocess
from settings import WORK,WEIGHT,ROOT,check_splits,ids,image_path,plan,annotation,digest,write
from rank import proposals_and_features,overlaps,context_features
from predict_one import load_weights
from proposals import micro_head,proposals
from voc_kd_inputs.voc_heads import ImageGeometry
from voc_kd_inputs.data import MEAN,STD

def sample(ids,idx,rng):
    # Produce balanced 2x2 composites. Full images are scaled with no annotation clipped.
    x=int(rng.integers(175,338));y=int(rng.integers(175,338))
    canvas=Image.new("RGB",(512,512));bb=[];lbl=[]
    for i,(l,t,r,b) in enumerate([(0,0,x,y),(x,0,512,y),(0,y,x,512),(x,y,512,512)]):
        sid=ids[(idx+i)%len(ids)]
        with Image.open(image_path(sid)) as f: im=f.convert("RGB")
        g=annotation(sid);h,w=g["shape"]
        a=min((b-t)/h,(r-l)/w)*rng.uniform(.73,1.)
        width=round(a*w);height=round(a*h)
        dx=l+(r-l-width)//2;dy=t+(b-t-height)//2
        im=im.resize((width,height),Image.Resampling.BILINEAR)
        boxes=g["boxes"].copy()
        boxes[:,0::2]*=width/w;boxes[:,1::2]*=height/h
        if rng.random()<.5:
            im=ImageOps.mirror(im);boxes[:,0::2]=width-boxes[:,2::-2]
        boxes[:,::2]+=dx;boxes[:,1::2]+=dy
        canvas.paste(im,(dx,dy));bb.append(boxes);lbl.append(g["labels"])
    tensor=torch.from_numpy(((np.asarray(canvas,dtype=np.float32)/255.-MEAN)/STD).transpose(2,0,1).copy())
    return (tensor,ImageGeometry.letterbox((512,512))),dict(boxes=np.concatenate(bb),labels=np.concatenate(lbl))

@torch.inference_mode()
def run():
    setup();check_splits()
    device=torch.device('cuda')
    student=load_weights(WEIGHT,device).eval()
    heads={}
    for run,e in [('p2_v1',8),('p2_v2',16),('p2_v2',24)]:
        heads[f"{run}_{e:02d}"]=micro_head(student,WORK/run/f"micro_{e:02d}.pth")
    t=time.monotonic()
    p=plan()
    source=ids("train")
    rng=np.random.default_rng(42)
    folder=WORK/"scalerank"
    folder.mkdir(exist_ok=True)
    splitrows={k:[] for k in heads}
    for view in range(3):
        names=list(source)
        if view:rng.shuffle(names)
        length=len(names) if not view else (len(names)+3)//4
        for i in range(0,length,4):
            if view==0:
                selected=names[i:i+4]
                batch=[preprocess(image_path(s),512) for s in selected]
                truth=[annotation(s) for s in selected]
            else:
                batch,truth=zip(*(sample(names,4*j,rng) for j in range(i,min(i+4,length))),strict=True)
            features,geos,raw=one_batch(student,batch)
            base=postprocess(raw,{"C":p},{},device)["C"]["joint"]
            for key,head in heads.items():
                props=proposals(head(features),geos)
                for d,r,a,g in zip(base,raw,props,truth,strict=True):
                    ref={**d,"confidence":d["class_probabilities"],"mask":r["mask"],"p":r["p"],"shape":r["shape"]}
                    micro=proposals_and_features(ref,a)
                    f=context_features(ref,micro,r)
                    iou=overlaps(micro['boxes'],g['boxes'])*(micro['labels'][:,None]==g['labels'])
                    base_overlap=overlaps(micro['boxes'],d['boxes'])*(micro['labels'][:,None]==d['labels'])
                    # Keep hard background examples with and without strong regular-head predictions.
                    y=iou.max(1,initial=0)
                    known=((base_overlap>=.5)&(d['scores'][None,:]>.1)).any(1)
                    splitrows[key].append((f,y,known))
            if i%256==0 or i+4>=length:
                print(view,i+len(batch),"/",length,round(time.monotonic()-t,1),flush=True)
    for k,data in splitrows.items():
        f,y,known=[np.concatenate(col) for col in zip(*data,strict=True)]
        np.savez_compressed(folder/(k+".npz"),x=f,y=y,known=known)
        for tag,keep in [("uniform",np.ones(len(y),bool)),("residual",~known)]:
            score=fit([(f[keep],(y[keep]>=.5).astype(float))],reg=32.)
            write(folder/(k+"_"+tag+".json"),score)
            print(k,tag,score["hits"],"/",score["n"],flush=True)
if __name__=="__main__":run()

