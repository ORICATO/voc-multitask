import itertools
import json

import numpy as np

from class_fusion import fit_thresholds, fuse
from evaluation import CACHE, OUT, average_f1, save_csv, save_json, validation_groups
from fusion import val_ids


def local_score(info, local, rule):
    base = fuse(info,rule["base"])
    response = np.asarray(local[rule["feature"]])
    region = 1. / (1. + np.exp(-np.clip((response-rule["center"])/8., -30,30)))
    weight = rule["weight"]
    return (1-weight)*base + weight*region


def screen(size):
    with np.load(CACHE/f"overview_{size}.npz") as data:
        info = {k:data[k] for k in data.files if k not in ("mask_matrices","truth")}
        labels = data["truth"]
    with np.load(CACHE/f"local_{size}.npz") as data:
        local = dict(data)
    groups = validation_groups(val_ids())
    base_options = json.loads((CACHE/f"calibrated_{size}.json").read_text(encoding="utf-8"))
    bases = []
    for metric in ("oof","dev_rule_all","calibrated_all","dev"):
        for r in sorted(base_options,key=lambda r:-r[metric])[:4]:
            if r["rule"] not in bases:
                bases.append(r["rule"])
    results=[]
    centers = {"peak":38., "best4":32., "best8":26., "window3":22., "window5":16.}
    for base,(key,center),weight in itertools.product(bases, centers.items(),(.10,.20,.35,.50)):
        rule = {"base":base, "feature":key, "center":center, "weight":weight}
        x = local_score(info,local,rule)
        for penalty in (None,.4,.1,.0):
            limits = fit_thresholds(x,labels,groups["dev"],penalty)
            pred = x>=limits
            all_limits = fit_thresholds(x,labels,groups["all"],penalty)
            calibrated = float(average_f1(x>=all_limits,labels).mean())
            folds = np.array_split(np.random.default_rng(42).permutation(len(labels)),5)
            oof = np.zeros_like(labels,dtype=bool)
            for fold in folds:
                fit = np.setdiff1d(groups["all"],fold)
                oof[fold] = x[fold] >= fit_thresholds(x,labels,fit,penalty)
            dev_f1,hold_f1,all_f1 = (float(average_f1(pred[idx],labels[idx]).mean()) for idx in groups.values())
            results.append({"size":size,"penalty":penalty,"dev":dev_f1,"hold":hold_f1,"dev_rule_all":all_f1,
                            "calibrated_all":calibrated,"oof":float(average_f1(oof,labels).mean()),
                            "dev_thresholds":limits.tolist(),"all_thresholds":all_limits.tolist(),"rule":rule})
    save_json(CACHE / f"local_options_{size}.json",results)
    print(size,"peak calibrated",round(max(r["calibrated_all"] for r in results),6),
          "best OOF",round(max(r["oof"] for r in results),6),
          "best single global",round(max(r["calibrated_all"] for r in results if r["penalty"] is None),6),flush=True)
    return [{k:v for k,v in row.items() if not k.endswith("thresholds")} for row in results]


if __name__=="__main__":
    records=[]
    for size in (512,608,576,544,480):
        records += screen(size)
        save_csv(OUT/"local_fusion.csv", records)
