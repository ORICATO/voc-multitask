"""Threshold calibration, with optional classification-specific validation thresholds."""
import itertools
import json

import numpy as np

from evaluation import CACHE, OUT, average_f1, validation_groups, save_csv, save_json
from fusion import classify, val_ids


def rule_grid():
    yield {}
    for p, strong, gate, threshold, plant in itertools.product(
            (.20,.30,.40,.50,.60,.70), (.52,.60,.70,.75,.85,1.),
            ("one","s05","s10","s20","soft","soft10"),
            (.25,.32,.36,.40,.45,.50,.55), (True,False)):
        yield dict(image=p, strong=strong, gate=gate, threshold=threshold, plant=plant)


def class_sweep(size):
    with np.load(CACHE / f"overview_{size}.npz") as data:
        info = {k: data[k] for k in data.files if k not in ("truth", "mask_matrices")}
        labels = data["truth"]
    groups = validation_groups(val_ids())
    settings = list(rule_grid())
    predictions = np.stack([classify(info, rule) for rule in settings])
    dev = groups["dev"]
    dev_score = average_f1(predictions[:,dev],labels[dev]).mean(-1)
    top = np.argsort(-dev_score,kind="stable")[:8]
    additional = []
    for j in top:
        rule = settings[j]
        for area, min_det in itertools.product((.001,.005,.01,.025,.05), (0.,.10,.20,.30)):
            additional.append({**rule, "area_gate":area,"area_det":min_det})
        for minimum, supported in itertools.product((.025,.05,.10,.15),(.10,.15,.20,.30)):
            additional.append({**rule, "rescue": minimum, "rescue_det":supported})
    settings.extend(additional)
    predictions = np.concatenate((predictions,np.stack([classify(info, rule) for rule in additional])))
    scores = {key:average_f1(predictions[:,idx],labels[idx]) for key,idx in groups.items()}
    means = {k:v.mean(1) for k,v in scores.items()}
    # Identical decisions count as a single classifier. Ties use the first rule in the fixed grid.
    _, unique = np.unique(np.packbits(predictions,axis=2).reshape(len(settings),-1),axis=0,return_index=True)
    unique = np.sort(unique)
    order = unique[np.argsort(-means["dev"][unique],kind="stable")]
    output = [{"size":size,"index":int(j),**{k:float(v[j]) for k,v in means.items()},
               "rule":json.dumps(settings[j],sort_keys=True)} for j in order]
    selected = {"original":{}, "dev_rule":settings[order[0]], "global_rule":settings[int(means["all"].argmax())]}
    for name in ("dev_rule","global_rule"):
        print(size, name, selected[name], {g:round(float(average_f1(classify(info,selected[name])[ix],labels[ix]).mean()),5)
                                         for g,ix in groups.items()},flush=True)
    save_json(CACHE / f"class_options_{size}.json", selected)
    return output


if __name__ == "__main__":
    records=[]
    for size in (512,480,544,448,576,416,608):
        records.extend(class_sweep(size))
    save_csv(OUT / "classification_screen.csv", records)
