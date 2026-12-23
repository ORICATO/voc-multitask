"""Descriptive paired image bootstrap, conditional on the models already chosen."""
import numpy as np
from settings import ROOT,ids,read,write,area512,annotation
from val_metrics import match_one_image,ap_for_boxes

def predictions(name):
    with np.load(ROOT/"复核"/(name+"_315.npz"),allow_pickle=False) as db:
        assert db["ids"].tolist()==ids("validation")
        splits=np.cumsum(db["counts"])[:-1]
        keys=["boxes","labels","scores"]
        return [dict(zip(keys,row)) for row in zip(*[np.split(db[k],splits) for k in keys],strict=True)]

def summary(pred,gt,weights):
    lengths=np.array([len(d["boxes"]) for d in pred])
    img=np.repeat(np.arange(len(gt)),lengths)
    conf=np.concatenate([d["scores"] for d in pred])
    label=np.concatenate([d['labels'] for d in pred])
    links=[match_one_image(d,g) for d,g in zip(pred,gt)]
    hit=np.concatenate(links)>=0
    count=np.stack([np.bincount(g["labels"],minlength=21)[1:] for g in gt])
    is_small=[area512(g["boxes"],g["shape"])<1024 for g in gt]
    stp=np.array([s[m[m>=0]].sum() for s,m in zip(is_small,links)])
    sgt=np.array([s.sum() for s in is_small])
    small_recall=(weights@stp)/np.maximum(1,weights@sgt)
    m=np.zeros(len(weights),float)
    for k in range(20):
        idx=np.flatnonzero(label==k+1)
        ix=idx[np.argsort(-conf[idx],kind="stable")]
        tp=hit[ix]
        if not tp.any():continue
        ix=ix[:np.where(tp)[0][-1]+1]
        per=weights@count[:,k]
        for j in range(0,len(weights),100):
            w=weights[j:j+100,img[ix]]
            total=w.cumsum(1)[:,hit[ix]]
            good=w[:,hit[ix]]
            pre=good.cumsum(1)/np.maximum(1,total)
            m[j:j+100]+=(np.maximum.accumulate(pre[:,::-1],axis=1)[:,::-1]*good).sum(1)/np.maximum(1,per[j:j+100])/20
    # Compare compressed TP-stream calculation against direct AP on one replicated image set.
    test=np.repeat(np.arange(len(gt)),weights[1])
    direct=ap_for_boxes([pred[i] for i in test],[gt[i] for i in test]).mean()
    assert abs(direct-m[1])<1e-10
    return m,small_recall

def run():
    ns=ids("validation")
    rng=np.random.default_rng(42)
    out={}
    base=read(ROOT/"review.json")
    for group in ("validation","review"):
        subset=set(ids(group))
        keep=[i for i,n in enumerate(ns) if n in subset]
        gt=[annotation(ns[i]) for i in keep]
        n=len(gt)
        weights=np.vstack([np.ones((1,n),dtype=int),rng.multinomial(n,np.full(n,1/n),size=5000)])
        valid=weights@np.array([(area512(g["boxes"],g["shape"])<1024).sum() for g in gt])>0
        out[group]={"image_count":n,"resamples":5000,"small_valid":int(valid[1:].sum())}
        parts={}
        for name in ("C","S"):
            records=predictions(name)
            parts[name]=summary([records[i] for i in keep],gt,weights)
            assert abs(parts[name][0][0]-base[name][group]["AP50"])<1e-10
            assert abs(parts[name][1][0]-base[name][group]["sRecall"])<1e-10
        for j,k in enumerate(["AP50","small_recall"]):
            gain=100*(parts['S'][j]-parts['C'][j])
            draws=gain[valid if j==1 else np.ones(len(gain),bool)][1:]
            out[group][k]={"delta_pp":gain[0],"resample_2.5_97.5_pp":np.quantile(draws,[.025,.975])}
    print(out)
    write(ROOT/"复核"/"配对重采样.json",out)
if __name__=="__main__":run()
