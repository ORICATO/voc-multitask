"""Factorial comparisons on development images. Use only large proposal geometry."""
import argparse
from settings import WORK,ROOT
from regions import load_results,adjust
from roi_screen import dev
from protocol import dsummary,print_det,save_csv

def designs():
    for step,gate in [(0.,"uniform"),(.35,"weak"),(.40,"sure"),(.65,"dynamic"),(.90,"dynamic"),(.55,"uniform")]:
        for rank in (0.,.20,.40):
            for supplement,relabel in [(0,0),(.7,0),(0,.75),(.7,.75)]:
                yield dict(update=step,gate=gate,rank=rank,signal="semantic",supplement=supplement,relabel=relabel)
def run(a):
    ds,gt,cand=dev()
    base=dsummary(ds,gt)
    print_det("base",base)
    rows=[]
    for e in a.epochs:
        pred=load_results(WORK/a.run/f"dev_{e:02d}.npz")
        block=[]
        for config in designs():
            adj=[adjust(d,r,c,**config) for d,r,c in zip(ds,pred,cand,strict=True)]
            result=dsummary(adj,gt)
            block.append(dict(epoch=e,**config,**result))
        for key in ["AP50","AP75","balance"]:
            high=max(block,key=lambda r:r[key] if key!="balance" else r["AP50"]+.13*r["AP75"]-.0004*max(0,r["fp50"]-base["fp50"]))
            print_det((e,key,{k:high[k] for k in ["update","rank","gate","supplement","relabel"]}),high)
        rows+=block
        save_csv(ROOT/(a.run+"_ablate_dev.csv"),rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,nargs="+",default=[8,12,16,20])
    p.add_argument("--run",default="roi")
    run(p.parse_args())

