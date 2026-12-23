"""Fit class thresholds and limited local/global routing on validation folds."""
import json

import numpy as np

from class_fusion import GRID, fit_thresholds
from evaluation import CACHE, OUT, average_f1, save_csv, save_json, validation_groups
from fusion import val_ids
from local_screen import local_score


def choose_rules(options):
    rules=[]
    for metric in ("oof","dev_rule_all","calibrated_all","dev"):
        for option in sorted(options,key=lambda r:-r[metric])[:6]:
            if option["rule"] not in rules:
                rules.append(option["rule"])
    return rules


def fit_route(x,truth,indices,strength):
    # Rule 0 is the lead shared rule. Penalize switching evidence and distant thresholds.
    candidates=x[:,indices]
    target=truth[indices]
    f=np.stack([average_f1(value[None]>=GRID[:,None,None],target) for value in candidates])
    center=f.mean(2).argmax(1)
    distance=np.abs(GRID[None,:]-GRID[center,None])
    penalty=(strength*distance[:,:,None]/np.sqrt(np.maximum(1,(target==1).sum(0)))) + 1.e-6*distance[:,:,None]
    objective=f-penalty
    objective[1:]-=strength*.05 + 1.e-7
    choice=objective.reshape(-1,20).argmax(0)
    return choice//len(GRID),GRID[choice%len(GRID)]


def routed_score(info,local,policy):
    decisions = np.asarray(policy["choice"],dtype=int)
    values = np.stack([local_score(info,local,r) for r in policy["rules"]],axis=-2)
    return values[..., decisions,np.arange(20)]


def build(size):
    with np.load(CACHE/f"overview_{size}.npz") as f:
        info={key:f[key] for key in f.files if key not in ("mask_matrices","truth")}
        labels=f["truth"]
    with np.load(CACHE/f"local_{size}.npz") as f:
        local=dict(f)
    options=json.loads((CACHE/f"local_options_{size}.json").read_text())
    rules=choose_rules(options)
    x=np.stack([local_score(info,local,r) for r in rules])
    groups=validation_groups(val_ids())
    folds=np.array_split(np.random.default_rng(42).permutation(len(labels)),5)
    results=[]
    for n in (1,3,len(rules)):
        for penalty in (0.,.1,.3,.6):
            estimates=np.zeros_like(labels,dtype=bool)
            for held in folds:
                fit=np.setdiff1d(groups["all"],held)
                chosen,cut=fit_route(x[:n],labels,fit,penalty)
                estimates[held]=(x[chosen,:,np.arange(20)].T[held]>=cut)
            for split in ("dev","all"):
                lr,th=fit_route(x[:n],labels,groups[split],penalty)
                policy={"rules":rules[:n],"choice":lr.tolist(),"thresholds":th.tolist()}
                pred=routed_score(info,local,policy)>=th
                assert np.array_equal(pred,x[lr,:,np.arange(20)].T>=th)
                row={"size":size,"fit":split,"regularization":penalty,"rule_count":n,
                     **{g:float(average_f1(pred[ix],labels[ix]).mean()) for g,ix in groups.items()},
                     "oof":float(average_f1(estimates,labels).mean()),"policy":policy}
                results.append(row)
    for split in ("dev","all"):
        best=max((r for r in results if r["fit"]==split),key=lambda r:r["all"])
        print(size,split,{k:round(best[k],5) for k in ("dev","hold","all","oof")},flush=True)
    save_json(CACHE/f"routed_{size}.json",results)
    return results


if __name__=="__main__":
    records=[]
    for size in (512,480,544,576,608):
        records.extend({k:v for k,v in row.items() if k!="policy"} for row in build(size))
    save_csv(OUT/"class_policies.csv",records)
