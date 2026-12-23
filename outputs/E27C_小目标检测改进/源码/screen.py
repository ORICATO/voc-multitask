"""Dev-only comparison, never read verification annotations here."""
import argparse
from settings import read,WORK,ROOT
from measure import getset,cached,reference,metrics,quick
from val_metrics import save_csv
from rank import proposals_and_features,calibrated,merge

def candidates(source,names,refs):
    return [proposals_and_features(r,cached(source,n)) for n,r in zip(names,refs,strict=True)]
def apply(refs,features,policy,config):
    return [merge(r,f,calibrated(f["X"],policy),**config) for r,f in zip(refs,features,strict=True)]
def settings(t):
    if t=="raw":
        return [dict(mode="rank",radius=48,threshold=.025,scale=.35,vote=False,overlap=.48,budget=6)]
    if t=="rules":
        return [dict(mode="rank",radius=48,threshold=.025,scale=.8,vote=False,overlap=.48,budget=6)]
    return [dict(mode=mode,radius=radius,threshold=.015,scale=scale,vote=vote,overlap=.48,budget=6)
        for mode,scale in [("fill",.7),("rank",.7),("rank",1.)] for radius in (44,64) for vote in (True,False)]
def screen(cfg):
    names,refs,gt=getset("development")
    base=metrics([reference(r) for r in refs],gt)
    quick("base",base)
    rows=[dict(source="C",policy="none",**base)]
    for name in cfg.source:
        fs=candidates(name,names,refs)
        for policy in cfg.policy:
            if policy=="logistic":
                f=WORK/"rank"/(name+".json")
                if not f.exists():continue
                spec=read(f)
            else:spec={"type":policy}
            batch=[]
            for param in settings(policy):
                det=apply(refs,fs,spec,param)
                metric=metrics(det,gt)
                batch.append(dict(source=name,policy=policy,**param,**metric))
            best=max(batch,key=lambda r:(r["sHit50"],r["sAP50"],r["AP50"]))
            quick(name+"/"+policy,best)
            rows.extend(batch)
    save_csv(ROOT/(cfg.name+".csv"),rows)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",nargs="+",default=["raw","up2","up3","p2_v1_02","p2_v1_04","p2_v1_08","p2_v1_12","p2_v1_16"])
    p.add_argument("--name",default="development_screen")
    p.add_argument("--policy",nargs="+",default=["raw","rules","logistic"])
    screen(p.parse_args())

