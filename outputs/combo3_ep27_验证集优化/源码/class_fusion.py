"""Fit class thresholds from calibration IDs only. Report cross-fitted and fitted F1 separately."""
import json
import itertools
import numpy as np

from evaluation import CACHE, OUT, average_f1, save_csv, save_json, validation_groups
from fusion import val_ids


def fuse(info, spec):
    p = info["image"]
    d = info["maximum"]
    supported = info[spec["gate"]]
    area = np.sqrt(np.minimum(info["area"] / .04, 1))
    weight, inside, mask = spec["image"],spec["supported"],spec["area"]
    if spec["kind"] == "linear":
        return weight*p + inside*supported + mask*area + (1.-weight-inside-mask)*d
    if spec["kind"] == "union":
        return np.maximum.reduce((p*weight,d*(1.-inside),supported,area*mask))
    if spec["kind"] == "blend":
        strongest = np.maximum(d*(1.-inside),supported)
        return strongest + weight*p*(1-strongest) + mask*area*(1.-p)
    raise ValueError(spec["kind"])


def grid():
    for gate,coefficient,mask,inside in itertools.product(
            ("one","s10","s20","soft","soft10"),(.05,.2,.35,.5), (0.,.05,.15), (0.,.2,.35)):
        if coefficient+mask+inside <= 1:
            yield dict(kind="linear",gate=gate,image=coefficient,area=mask,supported=inside)
        yield dict(kind="blend",gate=gate,image=coefficient,area=mask,supported=inside)
    for gate,p,d,mask in itertools.product(("one","s05","s10","s20","soft","soft10"),(.5,.7,.9),(.2,.35,.5),(0.,.3)):
        yield dict(kind="union",gate=gate,image=p,area=mask,supported=d)


GRID = np.round(np.arange(.20,.81,.025),3)


def fit_thresholds(values, truth, fit_ids, penalty):
    pred = values[None,fit_ids,:] >= GRID[:,None,None]
    metric = average_f1(pred, truth[fit_ids])
    center = int(np.argmax(metric.mean(1) - .00005 * np.abs(GRID-.50)))
    if penalty is None:
        return np.full(20, GRID[center])
    support = (truth[fit_ids] == 1).sum(0)
    cost = np.abs(GRID-GRID[center])[:,None] * (penalty / np.sqrt(np.maximum(1,support)[None,:]) + .00001)
    selected = (metric - cost).argmax(0)
    selected[support < 4] = center
    return GRID[selected]


def scores(info, labels, size):
    groups = validation_groups(val_ids())
    settings = list(grid())
    trials = []
    for idx, spec in enumerate(settings):
        x = fuse(info,spec)
        for penalty in (None,.40,.10,.0):
            limits = fit_thresholds(x,labels,groups["dev"],penalty)
            dev_pred = x >= limits
            all_limits = fit_thresholds(x,labels,groups["all"],penalty)
            all_pred = x >= all_limits
            dev_f1,hold_f1,all_f1 = (average_f1(dev_pred[subset],labels[subset]).mean() for subset in groups.values())
            pooled = average_f1(all_pred,labels).mean()
            trials.append({"size":size,"index":idx,"penalty":penalty,"dev":float(dev_f1),
                           "hold":float(hold_f1),"dev_rule_all":float(all_f1),"calibrated_all":float(pooled),
                           "dev_thresholds":limits.tolist(),"all_thresholds":all_limits.tolist(),"rule":spec})

    # Calibrate on complementary folds; each prediction uses thresholds fitted without that image.
    folds = np.array_split(np.random.default_rng(42).permutation(len(labels)),5)
    for row in trials:
        x = fuse(info,row["rule"])
        oof = np.zeros_like(labels,dtype=bool)
        for test in folds:
            surrounding = np.setdiff1d(groups["all"],test)
            threshold = fit_thresholds(x,labels,surrounding,row["penalty"])
            oof[test] = x[test]>=threshold
        row["oof"] = float(average_f1(oof,labels).mean())
    save_json(CACHE / f"calibrated_{size}.json",trials)
    return trials


if __name__=="__main__":
    records=[]
    for size in (512,480,544,608,576,448,416):
        with np.load(CACHE/f"overview_{size}.npz") as data:
            info = {k:data[k] for k in data.files if k not in ("mask_matrices","truth")}
            options = scores(info,data["truth"],size)
        for col in ("dev","dev_rule_all","calibrated_all","oof"):
            best = max(options,key=lambda r:r[col])
            print(size,col,{k:round(best[k],5) for k in ("dev","hold","dev_rule_all","calibrated_all","oof")},flush=True)
        records.extend({k:v for k,v in row.items() if not k.endswith("thresholds")} for row in options)
        save_csv(OUT/"fusion_screen.csv",records)
