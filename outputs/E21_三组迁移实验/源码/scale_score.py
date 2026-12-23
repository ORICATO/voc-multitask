"""More robust ranking using training-only rescaled examples; selection on development IDs only."""
from settings import read,WORK,ROOT
from measure import getset,cached,reference,metrics,quick
from val_metrics import save_csv
from rank import proposals_and_features,calibrated,merge,context_features
import numpy as np

def models_for(source,method):
    if method in ("uniform","residual","mix"):
        cal=read(WORK/"scalerank"/(source+"_uniform.json"))
        if method!="uniform":cal['second']=read(WORK/"scalerank"/(source+"_residual.json"))
    elif method in ("raw","independent","rules"):cal={"type":method}
    else:cal={**read(WORK/"rank"/(source+".json")),"type":method}
    return cal

def rank_probs(f,spec,method):
    if method in ("uniform","residual","mix"):
        s=calibrated(f["extra"],spec)
        if method!="uniform":
            u=calibrated(f["extra"],spec["second"])
            if method=="residual":s=u
            else:s=np.maximum(.6*s+.4*u,calibrated(f["X"],{"type":"independent"}))
    else:s=calibrated(f["X"],spec)
    return s

def compute_features(ref,aux,raw=None):
    f=proposals_and_features(ref,aux)
    if raw is not None:f['extra']=context_features(ref,f,raw)
    return f

def extend(ref,aux,raw,method,spec,params):
    f=compute_features(ref,aux,raw if method in ("uniform","residual","mix") else None)
    return merge(ref,f,rank_probs(f,spec,method),**params)

def run():
    names,refs,gt=getset("development")
    base=metrics([reference(r) for r in refs],gt)
    quick("base",base)
    rows=[dict(source="C",policy="none",**base)]
    for name in ("p2_v1_08","p2_v2_16","p2_v2_24"):
        fs=[compute_features(r,cached(name,i),cached("raw",i)) for r,i in zip(refs,names)]
        for method in ["uniform","residual","mix"]:
            policy=models_for(name,method)
            sc=[rank_probs(f,policy,method) for f in fs]
            batch=[]
            for mode in ["rank","protect"]:
                for overlap in (.48,.60):
                    for vote in (True,False):
                        for radius in (44,64):
                            setting=dict(mode=mode,radius=radius,threshold=.01,scale=.65,vote=vote,overlap=overlap,budget=6)
                            det=[merge(r,f,s,**setting) for r,f,s in zip(refs,fs,sc)]
                            batch.append(dict(source=name,policy=method,**setting,**metrics(det,gt)))
            shortlist=[r for r in batch if r["AP50"]>=base["AP50"] and r["AP75"]>=base["AP75"]-.003 and r["fp50"]<=base["fp50"]+3]
            best=max(shortlist or batch,key=lambda r:(r["sHit50"],r["sAP50"],r["AP50"]))
            quick(name+"/"+method,best)
            rows.extend(batch)
    save_csv(ROOT/"dev_scale.csv",rows)
if __name__=="__main__":run()
