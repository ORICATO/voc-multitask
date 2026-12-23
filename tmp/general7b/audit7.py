"""Audit the segmentation-only general7b study, including frozen detector and classifier."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ablation6"))
from verify6 import COURSE, DATA, METRICS, PREVIOUS, RECIPES, SPLIT, equal, load, load_rows, read_masks, require, score, sha, validate_decisions

MODES = ("native", "joint")
SPLITS = ("dev", "hold")
VERSIONS = ("baseline", "selected")
ROWFILES = {f"{v}_{s}.jsonl" for s in SPLITS for v in VERSIONS}
EVIDENCE = ROWFILES | {"fit_diagnostics.json", "protocol.json", "selection.json", "selected_delta.pt"}
FILES = {"output/" + n for n in EVIDENCE | {"summary.json"}} | {"run7.py", "editor7.py", "cloud.log", "launch.sh"}
HISTORICAL = PREVIOUS / "权重编程消融实验/output"
CLASSES = {"macro_f1":"class_f1", "mAP50":"class_ap50", "mIoU":"class_iou"}


def area_name(row, size, cls):
    candidates = [b for b,c in zip(row["gt_boxes"], row["gt_classes"]) if c==cls+1]
    if not candidates:
        return "missing_box"
    fraction = max((x2-x1)*(y2-y1) for x1,y1,x2,y2 in candidates)/(size[0]*size[1])
    return "<5%" if fraction < .05 else "5-20%" if fraction < .20 else ">=20%"


def effects(base, edit, rows_a, rows_b, names, mode, sizes):
    classes = {}
    delta = {m: (edit[m] - base[m])*100 for m in METRICS}
    for metric, prefix in CLASSES.items():
        labels = (["background"] if prefix=="class_iou" else []) + names
        byclass = {c: (b-a)*100 for c,a,b in zip(labels,base[prefix],edit[prefix],strict=True) if a is not None and b is not None}
        foreground = [k for k in byclass if k != "background"]
        counts = dict(improved=sum(byclass[c]>1e-8 for c in foreground),
                      worsened=sum(byclass[c]<-1e-8 for c in foreground),
                      tied=sum(abs(byclass[c])<=1e-8 for c in foreground))
        ordered = sorted(foreground, key=byclass.get)
        classes[metric] = dict(deltas_pp=byclass, foreground_classes=counts,
            best={c:byclass[c] for c in ordered[-3:][::-1]}, worst={c:byclass[c] for c in ordered[:3]},
            excluding_plant_pp=float(np.mean([v for c,v in byclass.items() if c!="pottedplant"])))
    changes, bins = [], {}
    fp = Counter({"added":0,"removed":0})
    key = RECIPES[mode]["cls"]
    for a,b in zip(rows_a,rows_b,strict=True):
        require(a["id"] == b["id"], "paired ids")
        for i,(old,new,truth) in enumerate(zip(a["cls"][key],b["cls"][key],a["class_labels"],strict=True)):
            if truth == 0:
                continue
            bucket = None
            if truth == 1:
                bucket = area_name(a,sizes[a["id"]],i)
                stats = bins.setdefault(bucket, dict(positive=0,base_tp=0,edit_tp=0,gained=0,lost=0))
                stats["positive"] += 1
                stats["base_tp"] += old
                stats["edit_tp"] += new
                if new!=old:
                    stats["gained" if new else "lost"] += 1
            elif new!=old:
                fp["added" if new else "removed"] += 1
            if new!=old:
                changes.append(dict(id=a["id"], cls=names[i], label=truth, original=old, edited=new, size=bucket))
    seg=[]
    for rr in (rows_a,rows_b):
        mat=np.zeros(441, np.int64)
        for r in rr:
            ids,counts=r["seg"][RECIPES[mode]["seg"]]
            mat[ids] += counts
        mat=mat.reshape(21,21)
        seg.append(dict(fg_to_bg=int(mat[1:,0].sum()),bg_to_fg=int(mat[0,1:].sum()),
                        wrong_fg=int(mat[1:,1:].sum()-mat[1:,1:].trace())))
    return dict(delta_pp=delta, by_task=classes,
        mean_excluding_plant_pp=float(np.mean([v["excluding_plant_pp"] for v in classes.values()])),
        positive_by_area=bins,false_positives=fp,classification_changes=changes,
        seg_errors_baseline=seg[0],seg_errors_selected=seg[1])


def audit(stage):
    out=stage/"output"
    proto,lock,summary=[load(out/(n+".json")) for n in ("protocol","selection","summary")]
    history=load(HISTORICAL/"summary.json")
    historical_protocol=load(HISTORICAL/"protocol.json")
    joint=RECIPES["joint"]
    require(proto["locked_rules"]==joint and proto["joint_sha256"]==sha(PREVIOUS/"output/selection.json"), "locked joint rules")
    require(sha(SPLIT)==proto["split_sha256"] and proto["base_sha256"]==historical_protocol["checkpoints"]["original"]["sha256"],"base and split hashes")
    src_names={"run7.py":stage/"run7.py","editor7.py":stage/"editor7.py","overall5.py":PREVIOUS/"overall5.py","overall_rules.py":PREVIOUS/"overall_rules.py"}
    for name,p in src_names.items():
        require(sha(p)==proto["source_sha256"][name],"source "+name)
        if name in ("run7.py","editor7.py"):
            require(sha(p)==sha(HERE/name),"cloud vs local source "+name)
    require(summary["artifacts"].keys()==EVIDENCE,"manifest names")
    for name,digest in summary["artifacts"].items():
        require(sha(out/name)==digest,"manifest "+name)
    require(sha(out/"protocol.json")==lock["protocol_sha256"] and sha(out/"selection.json")==summary["selection_sha256"] and sha(out/"selected_delta.pt")==lock["patch_sha256"],"lock checksums")
    split=load(SPLIT)
    ids={s:proto[s+"_ids"] for s in SPLITS}
    require(all(ids[s]==split[s] for s in SPLITS), "development and held images")
    official=proto["official_order"]
    require(official==history["official_order"] and len(set(official))==315,"ordered validation")
    allids=sorted((DATA/"split_trainval.txt").read_text(encoding="utf-8-sig").split())
    random.Random(42).shuffle(allids)
    train=allids[:round(.8*len(allids))]
    require(train==proto["train_ids"] and allids[len(train):]==official and len(train)==len(set(train)), "original training partition")
    fit=load(out/"fit_diagnostics.json")
    require(fit["train_ids"]==train and fit["n_train"]==len(train),"actual calibration pass membership")
    require(set(train).isdisjoint(official) and set(ids["dev"]).isdisjoint(ids["hold"]) and set(official)==set(ids["dev"]+ids["hold"]),"no split overlap")
    require(datetime.fromisoformat(proto["started_utc"])<=datetime.fromisoformat(lock["sealed_utc"])<=datetime.fromisoformat(summary["finished_utc"]),"timing")
    grid=proto["candidates"]
    require(len(grid)==len(set(grid)) and grid[0]=="identity" and list(lock["development"])==grid, "candidate order")
    for candidate in grid:
        s=lock["development"][candidate]
        require(s["n"]==len(ids["dev"]) and abs(s["mean"]-np.mean([s[m] for m in METRICS[:3]]))<1e-12,"candidate score "+candidate)
    maximum=max(lock["development"][n]["mean"] for n in grid)
    choice=next(n for n in grid if lock["development"][n]["mean"]>=maximum-1e-12)
    require(choice==summary["selected"]==lock["selected"], "locked selection")
    log=(stage/"cloud.log").read_text(encoding="utf-8").splitlines()
    fit_done=log.index(f"FIT_DONE {len(train)}")
    seal=log.index(f"GENERAL7_LOCKED {choice} {sha(out/'selection.json')}")
    end=next(i for i,row in enumerate(log) if row.startswith("GENERAL7_DONE "))
    tags=["candidate_"+name for name in grid]+[v+"_"+s for v in VERSIONS for s in SPLITS]
    require(set(summary["batches"])==set(tags), "forward tags")
    actual=[(i,l) for i,l in enumerate(log) if l.startswith("FORWARD ")]
    expected=[]
    for tag in tags:
        n=len(ids["hold"] if tag in ("baseline_hold","selected_hold") else ids["dev"])
        sizes=[min(8,n-i) for i in range(0,n,8)]
        require(sizes==summary["batches"][tag], "forward batch size "+tag)
        for batch,count in enumerate(np.cumsum(sizes),1):
            expected.append(f"FORWARD {tag} {batch} {count}")
    require(expected==[l for i,l in actual], "per-batch forward ordering")
    for i,line in actual:
        require((fit_done<i<seal) if line.startswith("FORWARD candidate_") else (seal<i<end), "selection before holdout")
    hist=read_masks(official)
    sizes={}
    for iid in official:
        with Image.open(DATA/"trainval/trainval_images"/(iid+".jpg")) as im:
            sizes[iid]=im.size
    metric,records={},{}
    max_drift=0.
    for version in VERSIONS:
        partitions={}
        for split_name in SPLITS:
            rows=load_rows(out/f"{version}_{split_name}.jsonl")
            require([r["id"] for r in rows]==ids[split_name], "prediction IDs")
            old=load_rows(HISTORICAL/f"original_{split_name}.jsonl")
            for a,b in zip(rows,old,strict=True):
                validate_decisions(a)
                for fld in ("id","class_labels","small","gt_classes"):
                    require(a[fld]==b[fld], "annotation "+fld)
                require(np.allclose(a["gt_boxes"],b["gt_boxes"],rtol=0,atol=.0002), "GT boxes")
                a["_mask_hist"]=hist[a["id"]]
            partitions[split_name]=rows
        indexed={r["id"]:r for rr in partitions.values() for r in rr}
        partitions["all"]=[indexed[i] for i in official]
        metric[version]={}
        for sp,rr in partitions.items():
            metric[version][sp]={}
            for mode in MODES:
                scores=score(rr,RECIPES[mode])
                equal(scores,summary["scores"][version][sp][mode],f"{version} {sp} {mode}")
                if version=="baseline":
                    max_drift=max(max_drift,*[abs(scores[k]-history["scores"]["original"][sp][mode][k]) for k in METRICS])
                if sp=="dev" and mode=="joint":
                    equal(scores,lock["development"]["identity" if version=="baseline" else choice],"locked fit confirmation")
                metric[version][sp][mode]=scores
        records[version]=partitions
    require(max_drift<.001,"baseline same three historical task metrics")
    result={}
    for sp in (*SPLITS,"all"):
        result[sp]={}
        for mode in MODES:
            result[sp][mode]=effects(metric["baseline"][sp][mode],metric["selected"][sp][mode],
                                     records["baseline"][sp],records["selected"][sp],proto["classes"],mode,sizes)
    segments=("heads.segmentation.",)
    for name in grid:
        require(all(k.startswith(segments) for k in lock["edits"][name]), "candidate edits outside segmentation "+name)
    for a,b in zip(records["baseline"]["all"],records["selected"]["all"],strict=True):
        require(a["class_probabilities"]==b["class_probabilities"] and a["cls"]["native"]==b["cls"]["native"],
                "raw classification changed in a segmentation-only edit")
        for field in ("boxes", "box_classes"):
            equal(a[field],b[field],"raw detection "+field+" "+a["id"])
        equal(a["det"]["identity"],b["det"]["identity"],"raw detection scores "+a["id"])
    return dict(verification="Paired per-image classification, detection AP, and original-mask segmentation histograms recomputed",
                selected=choice, train=len(train), max_round6_baseline_drift=max_drift, effects=result,
                segmentation_only_all_candidates=True, raw_classifier_and_detector_preserved_images=len(official),
                n_forward_batches=len(actual), selection_sha256=sha(out/"selection.json"), summary_sha256=sha(out/"summary.json"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="general7_checked_",dir=args.destination.parent) as tmp:
        stage=Path(tmp)/"evidence"
        with zipfile.ZipFile(args.archive) as z:
            require(len(z.namelist())==len(FILES) and set(z.namelist())==FILES and z.testzip() is None,"archive files and CRC")
            z.extractall(stage)
        result=audit(stage)
        result["archive_sha256"]=sha(args.archive)
        (stage/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if args.destination.exists():
            for f in stage.rglob("*"):
                if f.is_file():
                    dest=args.destination/f.relative_to(stage)
                    require(dest.is_file() and sha(dest)==sha(f),"changed destination "+str(dest))
        else:
            stage.rename(args.destination)
    print(json.dumps({k:result[k] for k in ("verification","selected","train","max_round6_baseline_drift","n_forward_batches")},ensure_ascii=False))
    for sp in (*SPLITS,"all"):
        print(sp,result["effects"][sp]["joint"]["delta_pp"])


if __name__=="__main__":
    main()
