"""Use only development images for candidate design."""
import argparse,time
import torch
import numpy as np
from roi import RegionHead,region_predictions
from regions import candidates
from settings import WORK,ROOT,ids,image_path
from protocol import get
from study import base_net
from inference import preprocess
from edge_data import FIELDS

@torch.inference_mode()
def run(a):
    device=torch.device('cuda')
    student=base_net(device)
    nets={}
    for epoch in a.epochs:
        model=RegionHead().eval().to(device)
        model.load_state_dict(torch.load(WORK/a.run/f"roi_{epoch:02d}.pth",map_location=device,weights_only=True))
        nets[epoch]=model
    names=ids("development")
    rows={e:[] for e in nets}
    start=time.monotonic()
    for i in range(0,len(names),4):
        subset=names[i:i+4]
        batch=[preprocess(image_path(j),512) for j in subset]
        pixels,geos=zip(*batch,strict=True)
        features=student.student.backbone(torch.stack(pixels).to(device))
        det=[]
        for j in subset:
            d=get(j,fields=FIELDS)
            c=candidates(d)
            det.append(dict(boxes=c["boxes"],index=np.arange(len(c["boxes"])),shape=d["shape"]))
        for ep,model in nets.items():
            rows[ep].extend(region_predictions(model,features,det,geos))
    for e,items in rows.items():
        n=[len(x["index"]) for x in items]
        np.savez(WORK/a.run/f"dev_{e:02d}.npz",n=n,**{k:np.concatenate([x[k] for x in items]) for k in ("category","quality","corrected")})
    print("dev proposals",sum(n),"elapsed",round(time.monotonic()-start,1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",nargs="+",type=int,default=[2,4,8,12,16,20])
    p.add_argument("--run",default="roi")
    run(p.parse_args())

