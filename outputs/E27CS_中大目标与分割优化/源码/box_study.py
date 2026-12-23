"""Dev-only localization and rank experiments. Never edit P2 or use a class-specific setting."""
from settings import WORK,ROOT,ids,area512,annotation,write,read
from edge_input import selected
from edge_data import FIELDS
from protocol import dset,get,print_det,dsummary
from val_metrics import save_csv,overlaps
import numpy as np
from pathlib import Path
import argparse

def refine(d,extra,update=.0,quality=0.,rank="q",gate="all",suppression=0.):
    idx=extra["index"]
    b,l,s=[d[k].copy() for k in ("boxes","labels","scores")]
    if len(idx):
        assert np.all(area512(b[idx],d["shape"])>=64**2)
        q30,q50,q75,iou=extra["quality"].T
        box=extra["corrected"]
        qs={"q":.6*q50+.4*iou,"strict":.25*q50+.35*q75+.4*iou,"hit":q50,"iou":iou}[rank].clip(.0001,1.)
        base=s[idx]
        scale={"all":1.,"conf":q30,"strong":np.sqrt(base),"weak":1-base,"large":(area512(b[idx],d["shape"])>=96**2).astype(float)}[gate]
        b[idx]+=((box-b[idx])*(scale*update if np.isscalar(scale) else (scale*update)[:,None])).astype(np.float32)
        if quality:
            s[idx]=base*((.01+.99*qs)**quality)
        if suppression:
            same=l[idx,None]==l
            cross=overlaps(b[idx],b)
            stronger=(s[idx,None]<s[None,:])&same
            competition=(stronger*cross*s[None,:]).max(1,initial=0)
            s[idx]*=np.exp(-suppression*competition**2)
    order=np.argsort(-s,kind="stable")
    return dict(boxes=b[order],labels=l[order],scores=s[order])

def predict_dev(rows,folder,epochs):
    import torch
    from edges import EdgeNet
    from edge_input import patches
    torch.set_num_threads(3)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bank=[patches(d,selected(d)) for d in rows]
    im,x=[np.concatenate(v) for v in zip(*bank)]
    im=torch.from_numpy(im).to(device)
    x=torch.from_numpy(x).to(device)
    starts=np.cumsum([0]+[len(a) for a,b in bank])
    with torch.inference_mode():
        for ep in epochs:
            net=EdgeNet().to(device).eval()
            net.load_state_dict(torch.load(WORK/folder/f"edge_{ep:02d}.pth",map_location=device,weights_only=True))
            outs=[net(im[j:j+128],x[j:j+128]) for j in range(0,len(im),128)]
            qs=torch.cat([k[1] for k in outs]).sigmoid().cpu().numpy()
            offsets=torch.cat([k[2] for k in outs]).clip(-.27,.27).cpu().numpy()
            extra=[]
            for j,d in enumerate(rows):
                sl=slice(starts[j],starts[j+1])
                ix=selected(d);b=d['boxes'][ix].astype(np.float32)
                wh=np.maximum(1,b[:,2:]-b[:,:2]);h,w=d["shape"]
                box=(b+offsets[sl]*np.column_stack([wh,-wh])).clip(0,[w,h,w,h]).astype(np.float32)
                extra.append(dict(index=ix,corrected=box,quality=qs[sl]))
            yield ep,extra

def configs():
    yield dict(update=0.,quality=0.,gate='all',rank='q')
    for w in [.35,.7,1.]:
        for g in ["all","conf","strong","weak","large"]:
            yield dict(update=w,quality=0.,gate=g,rank='q')
    for rank in ["q","strict","iou","hit"]:
        for s in [.15,.4,.8]:
            yield dict(update=0.,quality=s,gate="all",rank=rank)
    for w in [.35,.7,1.]:
        for g in ["all","conf","strong"]:
            for rank in ["q","strict"]:
                for s in [.15,.4,.8]:
                    yield dict(update=w,quality=s,gate=g,rank=rank)

def run(args):
    names=ids("development")
    ds=[get(n,fields=FIELDS) for n in names]
    gt=[annotation(n) for n in names]
    base=dsummary(ds,gt)
    print_det("S",base)
    rows=[]
    for ep,extras in predict_dev(ds,args.folder,args.epochs):
        this=[]
        for cfg in configs():
            det=[refine(d,e,**cfg) for d,e in zip(ds,extras,strict=True)]
            stats=dsummary(det,gt)
            this.append(dict(epoch=ep,**cfg,**stats))
        rows.extend(this)
        for key in ["AP50","AP75"]:
            high=max(this,key=lambda r:r[key])
            print_det((ep,key,{k:high[k] for k in ["update","quality","gate","rank"]}),high)
        save_csv(ROOT/(args.folder+"_dev.csv"),rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="edge")
    p.add_argument("--epochs",type=int,nargs="+",default=[1,2,4,8,12])
    run(p.parse_args())

