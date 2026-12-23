"""Generate candidate-level training data from the training split only."""
import argparse,time
import numpy as np
from settings import WORK,ROOT,ids,check_splits,area512,digest,write
from protocol import target,get
from edge_input import selected,patches
from val_metrics import overlaps
FIELDS=("boxes","scores","labels","pool_boxes","pool_labels","pool_scores","image","class_probabilities","low","shape")
def sample(row,g,rng):
    # Include real proposals plus independently jittered boxes. Never expose labels or IDs as features.
    ix=selected(row)
    if len(ix)>24:ix=np.r_[ix[:16],rng.choice(ix[16:],8,replace=False)]
    groups=[row[k][ix] for k in ("boxes","scores","labels")]
    real=len(ix)
    valid=np.flatnonzero(area512(g["boxes"],g["shape"])>=56**2)
    if len(valid):
        sels=np.repeat(valid,9)
        b=g["boxes"][sels].astype(np.float32)
        h,w=row["shape"]; wh=b[:,2:]-b[:,:2]
        cent=(b[:,2:]+b[:,:2])*.5
        factor=rng.choice([.05,.10,.18,.26],size=(len(b),1))
        cent+=rng.standard_normal(cent.shape)*factor*wh
        ext=wh*np.exp(rng.standard_normal(wh.shape)*factor*1.35)*.5
        jitter=np.column_stack([cent-ext,cent+ext]).clip(0,[w,h,w,h]).astype(np.float32)
        keep=(area512(jitter,g["shape"])>=48**2)&((jitter[:,2:]-jitter[:,:2]).min(1)>5)
        fresh=jitter[keep];lab=g["labels"][sels[keep]]
        # Assign approximate confidence from the model's nearest same-class proposal.
        overlap=overlaps(fresh,row['boxes'])*(lab[:,None]==row["labels"])
        simulated=((overlap*row['scores'][None,:]).max(1,initial=0)*rng.uniform(.5,1.3,size=len(lab))).clip(.01,.99)
        groups=[np.r_[a,b] for a,b in zip(groups,[fresh,simulated,lab])]
    boxes,score,label=groups
    if not len(boxes):return None
    # Compute neighbourhood features for a synthetic box only against actual predictions.
    im,x=patches(row,ix)
    if len(boxes)>real:
        fake={**row,"boxes":boxes[real:],"scores":score[real:],"labels":label[real:]}
        t,z=patches(fake,np.arange(len(boxes)-real),peers=row)
        im=np.concatenate([im,t]);x=np.concatenate([x,z])
    raw=overlaps(boxes,g["boxes"])*(label[:,None]==g["labels"])
    match=raw.argmax(1)
    y=raw.max(1,initial=0)
    wh=np.maximum(1,boxes[:,2:]-boxes[:,:2])
    delta=(g["boxes"][match]-boxes)/np.column_stack([wh,-wh])
    return dict(patch=im,features=x,delta=delta.astype(np.float32),iou=y.astype(np.float32),actual=(np.arange(len(boxes))<real).astype(np.float32))

def generate(view):
    check_splits()
    folder=WORK/("edge_"+view)
    folder.mkdir(exist_ok=True,parents=True)
    names=ids("train")
    t=time.monotonic();total=positive=0
    for i in range(0,len(names),64):
        block=[]
        for j,sid in enumerate(names[i:i+64]):
            r=get(sid,view,FIELDS)
            item=sample(r,target(sid,view),np.random.default_rng(42+i+j+1258*(view=="jitter")))
            if item is not None:block.append(item)
        arrays={k:np.concatenate([a[k] for a in block]) for k in block[0]}
        total+=len(arrays['iou']);positive+=int((arrays['iou']>=.5).sum())
        np.savez(folder/f"shard_{i:04d}.npz",**arrays)
        if i%256==0 or i+64>=len(names):print(view,i,total,round(time.monotonic()-t,1),flush=True)
    write(folder/"info.json",dict(train_ids=digest(ROOT/"train_ids.txt"),images=len(names),rows=total,positive=positive))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("views",nargs="+",choices=["train","jitter"])
    for v in p.parse_args().views:generate(v)
