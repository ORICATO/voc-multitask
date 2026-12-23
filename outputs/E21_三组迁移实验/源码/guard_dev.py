"""Second-stage detector checks. Use fixed folds and retain only candidate rows computed on dev."""
from transfer import *
from measure import metrics

def variants():
    for m in [.55,.75]:
        for cap in [True,False]:
            for rel in [.2,.45]:
                for strength in [.8,1.4]:
                    yield dict(move=m,geometry="match",strength=strength,rank="protected",
                               supply=.38,budget=5,limit=.58,cap=cap,reliability=rel,novel="standard")
def det_config(row):
    return {k:(row[k]=='True' if k=="cap" else row[k] if k in ["geometry","rank","novel"] else int(row[k]) if k=="budget" else float(row[k])) for k in next(variants())}
def run():
    ns,ds,gt=dev_set()
    base=metrics(ds,gt)
    folds=np.array_split(np.arange(len(ns)),4)
    def fold_scores(p):
        return np.array([ap_for_boxes([p[i] for i in f],[gt[i] for i in f]).mean() for f in folds])
    old=fold_scores(ds)
    full=[]
    for epoch in [12,16,20,24,28,32]:
        d=[reduce_dense(bank("dense"+str(epoch),n)) for n in ns]
        tables=[context(q,p) for q,p in zip(ds,d)]
        chunk=[]
        for cfg in variants():
            z=[merge(q,p,t,**cfg) for q,p,t in zip(ds,d,tables)]
            m=metrics(z,gt)
            gains=fold_scores(z)-old
            chunk.append(dict(epoch=epoch,**cfg,**m,worst=float(gains.min()),folds_up=int((gains>0).sum()),
                              **{f"gain_{i+1}":val for i,val in enumerate(gains)}))
        valid=[x for x in chunk if x["AP50"]>=base['AP50'] and x["AP75"]>base["AP75"] and x["sHit50"]>=base["sHit50"] and x["fp50"]<=base["fp50"]+1 and x["tp50"]>=base["tp50"] and x["fp25"]<=base["fp25"]+5]
        for tag in ["AP50","AP75","robust"]:
            best=max(valid or chunk,key=lambda r:r[tag] if tag!='robust' else r["AP50"]+.10*r["AP75"]+.30*r["worst"])
            print(epoch,tag,*(best[k] for k in ('move','cap','reliability','novel','AP50','AP75','hit50','hit75','fp25','tp50','fp50','folds_up')),flush=True)
        full.extend(chunk)
        save_csv(ROOT/"guard_dev.csv",full)
if __name__=="__main__":run()
