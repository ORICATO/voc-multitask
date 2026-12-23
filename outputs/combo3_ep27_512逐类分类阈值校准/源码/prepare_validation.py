"""Rebuild the fixed 315-image score matrix without accessing any test data."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibrate import ROOT, NAMES, save_json
from class_policy import routed_score


def original_labels(dataset, ids):
    values=[]
    lookup=set(ids)
    for name in NAMES:
        path=dataset/"trainval"/"trainval_classification"/f"{name}_trainval.txt"
        with path.open(encoding="utf-8-sig") as file:
            data={sid:int(label) for sid,label in (line.split() for line in file if line.strip()) if sid in lookup}
        values.append([data[sid] for sid in ids])
    return np.array(values,dtype=np.int8).T


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--locked",type=Path,required=True)
    args=parser.parse_args()
    ids=(ROOT/"validation_ids.txt").read_text(encoding="utf-8-sig").split()
    base=json.loads(args.locked.read_text(encoding="utf-8"))["plans"]["shared_512"]
    assert base["size"]==512 and base["classification"]["thresholds"]==[.55]*20
    with np.load(args.cache/"overview_512.npz",allow_pickle=False) as file:
        features={k:file[k] for k in ("image","maximum","one","area")}
        labels=file["truth"]
    with np.load(args.cache/"local_512.npz",allow_pickle=False) as file:
        local={"peak":file["peak"]}
    truth=original_labels(args.dataset,ids)
    np.testing.assert_array_equal(labels,truth)
    scores=routed_score(features,local,base["classification"])
    save_json("A.json",base)
    np.savez(ROOT/"validation_inputs.npz",ids=ids,truth=truth,scores=scores)
    print("Verified validation labels and order", scores.shape, "ignored",int((truth==0).sum()))
