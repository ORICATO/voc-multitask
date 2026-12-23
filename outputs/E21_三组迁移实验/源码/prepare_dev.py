"""Only the 157 development examples are evaluated until the new selection is frozen."""
import argparse,time
import torch
from torch.nn import functional as F
import numpy as np
from rstudy import *
from inference import preprocess
from dense import DistributionHead,decode
from measure import metrics

def endpoint(d):
    return {k:d[k] for k in ("boxes","labels","scores","mask","class_present","class_probabilities")}

def load_head(path,device):
    head=DistributionHead().to(device)
    head.load_state_dict(torch.load(path,weights_only=True,map_location=device),strict=True)
    return head.eval().requires_grad_(False)
def dev_checkpoint(epochs,base=False,folder="dense"):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    protocol();net=frozen_plus(device)
    names=ids("development");heads={e:load_head(WORK/folder/f"dense_{e:02d}.pth",device) for e in epochs}
    start=time.monotonic();count=0
    with torch.inference_mode():
        for off in range(0,len(names),4):
            chunk=names[off:off+4]
            batch=[preprocess(image_path(sid),512) for sid in chunk]
            geos=[g for _,g in batch]
            if base:
                ds,feats,raw=net.compare(batch,["S+"],collect=True)
                for sid,d,r in zip(chunk,ds,raw,strict=True):
                    put("base",sid,**endpoint(d),shape=r["shape"],local=d["local"],priors=d["priors"])
                    put("semantic",sid,z=d['z'].cpu().numpy())
            else:
                feats=net.original.student.backbone(torch.stack([x for x,g in batch]).to(device))
            for e,h in heads.items():
                boxes=decode(h(feats),geos)
                for sid,b in zip(chunk,boxes,strict=True):
                    put(folder+str(e),sid,**b)
            count+=len(chunk)
            if off%60==0 or count==157:print("dev",count,"of 157",round(time.monotonic()-start,1),flush=True)
    if base:
        names,ds,gt=dev_set()
        truth=foreground(names); cls=np.stack([d['class_present'] for d in ds])
        matrix=np.stack([confusion(d["mask"],seg_target(n)) for d,n in zip(ds,names)])
        stats=dsummary(ds,gt,True)
        stats.update(macro_f1=average_f1(cls,truth).mean(),mIoU=mask_scores(matrix.sum(0))[0])
        stats["mean"]=(stats['macro_f1']+stats['mIoU']+stats['AP50'])/3
        expected=read(ROOT/"Plus.json")["development"]
        for k in ("AP50","AP75","macro_f1","mIoU"):
            assert abs(expected[k]-stats[k])<1e-6,(k,expected[k],stats[k])
        print(stats)
        write(WORK/"rbase_dev.json",stats)
        np.save(WORK/"base_cm.npy",matrix)
    print("verified model",SHA)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",action="store_true")
    p.add_argument("--epochs",nargs="*",type=int,default=[])
    p.add_argument("--run",default="dense")
    a=p.parse_args()
    dev_checkpoint(a.epochs,a.base,a.run)
