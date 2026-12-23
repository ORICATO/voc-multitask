"""Fit one L2 logistic ranking rule on training IDs. The only target is a foreground match."""
import argparse,time
import numpy as np
import torch
from scipy.optimize import minimize
from cache_study import one_batch
from cache_raw import setup
from inference import preprocess,postprocess
from settings import WORK,WEIGHT,ROOT,check_splits,ids,image_path,plan,annotation,digest,write
from rank import proposals_and_features,overlaps
from predict_one import load_weights
from proposals import micro_head,proposals,projected

def fit(data,reg=16.):
    x=np.concatenate([a[0] for a in data]).astype(np.float64)
    y=np.concatenate([a[1] for a in data])
    mu,std=x.mean(0),x.std(0).clip(.002,None)
    z=np.column_stack((((x-mu)/std).clip(-5.,5.),np.ones(len(x))))
    def obj(w):
        a=z@w
        loss=(np.logaddexp(a,0)-y*a).sum()+.5*reg*np.dot(w[:-1],w[:-1])
        grad=z.T@(1/(1+np.exp(-a.clip(-50,50)))-y)
        grad[:-1]+=reg*w[:-1]
        return loss,grad
    init=np.zeros(z.shape[1]);init[-1]=-5
    sol=minimize(obj,init,jac=True,method="L-BFGS-B",options=dict(maxiter=240,ftol=1.e-12))
    assert sol.success and np.isfinite(sol.x).all()
    return dict(type="logistic",mean=mu,std=std,w=sol.x[:-1],b=sol.x[-1],reg=reg,n=len(x),hits=int(y.sum()),
                train_ids_hash=digest(ROOT/"train_ids.txt"))

@torch.inference_mode()
def run(args):
    check_splits()
    names=ids("train")
    setup()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_weights(WEIGHT,device).eval()
    heads={f"{args.run}_{e:02d}":micro_head(model,WORK/args.run/f"micro_{e:02d}.pth") for e in args.epochs}
    p=plan()
    start=time.monotonic()
    keys=list(heads)
    if args.controls:keys+=["up2","raw"]
    pairs={name:[] for name in keys}
    for i in range(0,len(names),4):
        batchids=names[i:i+4]
        batch=[preprocess(image_path(x),512) for x in batchids]
        features,geos,raw=one_batch(model,batch)
        base=postprocess(raw,{"C":p},{},device)["C"]["joint"]
        proposals_by_name={key:proposals(h(features),geos) for key,h in heads.items()}
        if args.controls:
            proposals_by_name.update(up2=proposals(projected(model.heads.detection,features,2),geos),raw=raw)
        for j,sid in enumerate(batchids):
            r=raw[j];d=base[j]
            ref=dict(boxes=d["boxes"],labels=d["labels"],scores=d["scores"],p=r["p"],
                    confidence=d["class_probabilities"],mask=r["mask"],shape=r["shape"])
            gt=annotation(sid)
            for k,aux in proposals_by_name.items():
                small=proposals_and_features(ref,aux[j])
                iou=overlaps(small["boxes"],gt["boxes"])*(small["labels"][:,None]==gt["labels"])
                y=(iou.max(1,initial=0)>=.50).astype(float)
                pairs[k].append((small['X'],y))
        if i%128==0 or i+4>=len(names): print(i+len(batchids),"/1258",round(time.monotonic()-start,1),flush=True)
    for k,data in pairs.items():
        score=fit(data)
        write(WORK/"rank"/(k+".json"),score)
        print(k,score["hits"],"/",score["n"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="p2_v1")
    p.add_argument("--epochs",type=int,nargs="*",default=[4,8,12,16])
    p.add_argument("--controls",action="store_true")
    run(p.parse_args())

