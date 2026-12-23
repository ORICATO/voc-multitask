"""Evaluate distributions, coordinate transfer, rescore and proposal supplementation on development only."""
import argparse,time
from rstudy import *
from reconcile import evidence,reduce_dense,reconcile
from measure import metrics

def variants():
    for m in [.35,.60,.85]:
        yield dict(move=m,rank=0.,admit=0.,method='blend')
    for typ in ("reward","gain","blend","odds","adaptive"):
        for r in (.2,.4):
            for m in (0.,.5):
                yield dict(move=m,rank=r,admit=0.,method=typ)
    for m in (0.,.5):
        for r in (0.,.2):
            for s in (.40,.80):
                for lim in (.43,.60):
                    yield dict(move=m,rank=r,admit=s,method="blend",limit=lim)
def pr(name,m):
    print(name,"AP",*[round(m[k]*100,3) for k in ("AP50","AP75")],*[m[k] for k in ("hit50","hit75","sHit50","tp50","fp50")],flush=True)

def experiment(a):
    names,ds,gt=dev_set()
    base=metrics(ds,gt)
    pr("baseline",base)
    rows=[]
    for ep in a.epochs:
        dense=[reduce_dense(bank(a.run+str(ep),sid)) for sid in names]
        terms=[evidence(d,p) for d,p in zip(ds,dense)]
        alone=metrics(dense,gt)
        pr("solo "+str(ep),alone)
        rows.append(dict(ep=ep,method="alone",**alone))
        block=[]
        for cfg in variants():
            cand=[reconcile(d,p,t,**cfg) for d,p,t in zip(ds,dense,terms)]
            m=metrics(cand,gt)
            block.append(dict(ep=ep,**cfg,**m))
        for field in ("AP50","AP75","hit50"):
            highest=max(block,key=lambda d:(d[field],d["AP50"]))
            pr(str([ep,field]+[highest.get(f) for f in ("method","move","rank","admit","limit")]),highest)
        rows.extend(block)
        save_csv(ROOT/(a.name+".csv"),rows)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="dense")
    p.add_argument("--name",default="dense_dev")
    p.add_argument("--epochs",type=int,nargs="+",default=[4,8,12,16,20,24,28,32])
    experiment(p.parse_args())

