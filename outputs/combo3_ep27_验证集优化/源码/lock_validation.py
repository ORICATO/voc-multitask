"""Reproduce the finalists on 315 images. Freeze the short list before any test inference."""
import csv
import hashlib
import json
import time

import numpy as np
import torch

from cache_raw import setup
from evaluation import CACHE, DATA, METRICS, OUT, WEIGHT, save_csv, save_json, validation_groups
from fusion import val_ids
from paired import interval_report, measure
from quality import load_models
from run_combo3 import SHA256, load_model
from validate import run_size, summarize, validation_truth


def load_csv(filename):
    with (OUT/filename).open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def assemble():
    plans=json.loads((OUT/"validation_candidates.json").read_text(encoding="utf-8"))
    spatial = load_csv("spatial_evidence.csv")+load_csv("spatial_refit.csv")
    recovery = load_csv("small_recovery_576.csv")+load_csv("small_recovery_608.csv")
    trial={"hard050":{"size":512}}
    for name in ("shared_512","all_512","all_544","all_576","all_608","dev_576","shared_576"):
        config=plans[name]
        options=[r for r in spatial if r["recipe"]==name]
        if options:
            best=max(options,key=lambda r:float(r["all"]))
            config["spatial"] = [float(best[k]) for k in ("cam","presence","background")]
        if name.startswith("all_"):
            choices=[r for r in recovery if int(r["size"])==config["size"]]
            best=max(choices,key=lambda r:float(r["all"]))
            if int(best["budget"])>0:
                config["recovery"] = [int(best["budget"]),float(best["overlap"]),float(best["factor"])]
        trial[name]=config
    return trial


def lock():
    setup()
    if (OUT/"selected.json").exists():
        raise FileExistsError("Selection already frozen")
    ids=val_ids()
    truth=validation_truth(ids)
    groups=validation_groups(ids)
    plans=assemble()
    save_json(OUT/"finalists.json",plans)
    model,_=load_model(WEIGHT,torch.device("cuda"))
    auxiliary=load_models()
    dist={}
    results=[]
    all_classes=[]
    for size in (512,576,544,608):
        chosen={k:v for k,v in plans.items() if v["size"]==size}
        output=run_size(model,chosen,ids,size,auxiliary)
        for name,pair in output.items():
            for mode in ("native","joint"):
                scores,detail=summarize(truth,pair[mode],groups,name,check=True)
                results.extend({**r,"mode":mode} for r in scores)
                all_classes.extend({**r,"mode":mode} for r in detail)
                if mode=="joint":
                    f=scores[-1]
                    dist[name]=measure(pair[mode],truth)
                    np.testing.assert_allclose(dist[name][0],[f[k] for k in METRICS],atol=1.e-10,rtol=0.)
                    print(name, *(round(f[k],6) for k in (*METRICS,"export_mean")),"small",f["small_hits"],flush=True)
        del output
        save_csv(OUT/"finalist_validation.csv",results)
        save_csv(OUT/"finalist_per_class.csv",all_classes)
    summary={r["recipe"]:r for r in results if r["group"]=="all" and r["mode"]=="joint"}
    assert abs(summary["hard050"]["mean"]-.864096982)<1.e-6
    best=max(summary, key=lambda n:summary[n]["mean"])
    seg=max(summary, key=lambda n:summary[n]["mIoU"])
    cls=max(summary, key=lambda n:summary[n]["macro_f1"])
    choices={}
    for name,reason in ((best,"验证综合分最高"),(seg,"验证分割 mIoU 最高"),(cls,"验证分类 Macro-F1 最高"),
                        ("shared_512","原输入尺度，全类别共用参数，不依赖额外树模型")):
        if name!="hard050" and summary[name]["mean"] > summary["hard050"]["mean"]:
            choices.setdefault(name,[]).append(reason)
    validation={"selection_source":"315 validation images only", "checkpoint_sha256":SHA256,
                "reasons":choices,"plans":{n:plans[n] for n in choices},
                "auxiliary_sha256":{n:hashlib.sha256((OUT/f"box_{n}.txt").read_bytes()).hexdigest() for n in ("hit","iou")},
                "validation_results":{n:summary[n] for n in choices},"reference":summary["hard050"]}
    save_json(OUT/"selected.json",validation)
    save_csv(OUT/"validation_paired.csv",interval_report("validation315",dist,"hard050"))
    print("LOCKED",choices,hashlib.sha256((OUT/"selected.json").read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    lock()
