"""Dev selection only. Score changes cannot modify the list of protected detections."""
import argparse,time
from settings import WORK,ROOT,ids,annotation,area512
from protocol import print_det,get,dsummary,save_csv
from edge_data import FIELDS
from regions import candidates,adjust,load_results
import numpy as np

def variants():
    for weight in (.35,.65,.90):
        for gate in ("uniform","conf","weak","sure","large","dynamic"):
            yield dict(update=weight,gate=gate,rank=0.,signal="joint")
    for signal in ("joint","geometry","strict","semantic","presence","mix"):
        for rank in (.12,.35,.7):
            for weight,gate in [(0.,"uniform"),(.65,"uniform"),(.65,"weak")]:
                yield dict(update=weight,gate=gate,rank=rank,signal=signal)

def dev():
    names=ids("development")
    ds=[get(n,fields=FIELDS) for n in names]
    gt=[annotation(n) for n in names]
    cand=[candidates(d) for d in ds]
    return ds,gt,cand

def run(a):
    ds,gt,cand=dev()
    base=dsummary(ds,gt)
    print_det("base",base)
    rows=[]
    for e in a.epochs:
        pred=load_results(WORK/a.run/f"dev_{e:02d}.npz")
        assert all(len(p["corrected"])==len(c["boxes"]) for p,c in zip(pred,cand,strict=True))
        block=[]
        for config in variants():
            adjusted=[adjust(d,r,c,**config) for d,r,c in zip(ds,pred,cand,strict=True)]
            result=dsummary(adjusted,gt)
            block.append(dict(epoch=e,**config,**result))
        for key in ["AP50","AP75"]:
            high=max(block,key=lambda r:r[key])
            print_det((e,key,{k:high[k] for k in ["update","rank","gate","signal"]}),high)
        rows+=block
        save_csv(ROOT/(a.run+"_dev.csv"),rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,nargs="+",default=[2,4,8,12,16,20])
    p.add_argument("--run",default="roi")
    run(p.parse_args())

