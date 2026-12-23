"""Verify the frozen Cloud Studio comparison from ordered image records, then publish."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
COURSE = Path("大作业")
DATA = COURSE / "VOCdataset"
PREV = COURSE / "小盆栽误报约束_特征诊断与权重编辑/补充实验/output"
SPLIT = COURSE / "原图盆栽识别_权重编辑与检测辅助/results/split.json"
TARGET = COURSE / "三任务综合优化_单次前向"
sys.path.insert(0,str(COURSE / "基线（不包括权重）/_train"))
from metrics import detection_map

IDENTITY = {task: "identity" for task in ("cls","det","seg")}
NAMES = {"overall5.py","overall_rules.py","launch.sh","cloud.log",
         *{"output/"+s for s in ("protocol.json","selection.json","summary.json",
                                  "tuning.jsonl","dev.jsonl","hold.jsonl")}}


def require(test, field):
    if not test:
        raise ValueError(f"Verification failed: {field}")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def equal(actual, expected, context):
    if isinstance(expected, dict):
        require(actual.keys()==expected.keys(),context+" keys")
        for k,v in expected.items():
            equal(actual[k],v,context+" "+k)
    elif isinstance(expected,list):
        require(len(actual)==len(expected),context+" length")
        for i,v in enumerate(expected):
            equal(actual[i],v,context)
    elif isinstance(expected,float):
        require(math.isclose(float(actual),expected,rel_tol=0,abs_tol=1e-10),context)
    else:
        require(actual==expected,context)


def extract(archive,stage):
    with zipfile.ZipFile(archive) as z:
        files=[i for i in z.infolist() if not i.is_dir()]
        require(sorted(i.filename for i in files)==sorted(NAMES),"archive files")
        require(z.testzip() is None,"archive CRC")
        for i in files:
            path=stage/i.filename
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(z.read(i))


def classify(rows,key):
    gt=np.asarray([r["class_labels"] for r in rows])
    guess=np.asarray([r["cls"][key] for r in rows])
    require(gt.shape==(len(rows),20) and guess.shape==gt.shape and
            guess.dtype==bool and np.isin(gt,[-1,0,1]).all(),"VOC classification rows")
    tp=((gt==1)&guess).sum(0)
    fp=((gt==-1)&guess).sum(0)
    fn=((gt==1)&~guess).sum(0)
    f1=2*tp/np.maximum(1,2*tp+fp+fn)
    small=np.asarray([r["small"] for r in rows],dtype=bool)
    require(np.all(~small|(gt[:,15]==1)),"small labels")
    return dict(macro_f1=float(f1.mean()),class_f1=f1.tolist(),plant=dict(
        tp=int(tp[15]),fp=int(fp[15]),fn=int(fn[15]),f1=float(f1[15]),
        small_n=int(small.sum()),small_tp=int((small&guess[:,15]).sum())))


def detection(rows,key):
    truth=[dict(labels=r["gt_classes"],boxes=np.asarray(r["gt_boxes"]).reshape(-1,4)) for r in rows]
    pred=[dict(labels=r["box_classes"],boxes=np.asarray(r["boxes"]).reshape(-1,4),
               scores=np.asarray(r["det"][key])) for r in rows]
    require(all(len(x["scores"])==len(x["labels"])==len(x["boxes"]) and
                np.isfinite(x["scores"]).all() for x in pred),"detection fields")
    m,per=detection_map(pred,truth)
    return dict(mAP50=m,class_ap50=per)


def segmentation(rows,key):
    confusion=np.zeros((21,21),dtype=np.int64)
    for r in rows:
        idx,n=r["seg"][key]
        require(len(set(idx))==len(idx)==len(n) and all(0<=i<441 for i in idx) and all(v>0 for v in n),"seg matrix")
        single=np.zeros((21,21),dtype=np.int64)
        single.flat[idx]=n
        require(single.sum(1).tolist()==r["_mask_hist"], "seg ground-truth counts "+r["id"])
        confusion+=single
    intersection=np.diag(confusion)
    union=confusion.sum(0)+confusion.sum(1)-intersection
    per=[float(i/u) if u>0 else None for i,u in zip(intersection,union)]
    return dict(mIoU=float(np.mean([x for x in per if x is not None])),class_iou=per)


SCORERS={"cls":classify,"det":detection,"seg":segmentation}
METRICS={"cls":"macro_f1","det":"mAP50","seg":"mIoU"}


def score(rows,recipe):
    ans={"n":len(rows)}
    for task,method in recipe.items():
        ans.update(SCORERS[task](rows,method))
    ans["mean"]=sum(ans[k] for k in METRICS.values())/3
    return ans


def load_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def read_split_rows(out,tag,ids,prior,histograms):
    rows=load_rows(out/(tag+".jsonl"))
    require([r["id"] for r in rows]==ids,f"{tag} ordered IDs")
    for r in rows:
        iid=r["id"]
        old=prior[iid]
        require(old["labels"]==r["class_labels"] and old["small"]==r["small"],"original image labels "+iid)
        require(np.max(np.abs(np.asarray(r["class_probabilities"])-old["probs"]))<2e-5,"incumbent probabilities "+iid)
        box_cls=np.asarray(r["box_classes"])
        scores=np.asarray(r["det"]["identity"])
        det=scores[box_cls==16]
        mx=float(det.max()) if det.size else 0.
        require(abs(mx-old["det"])<2e-5,"incumbent plant detection "+iid)
        raw=np.asarray(r["class_probabilities"])>=.5
        raw[15]|=mx>=.5
        require(raw.tolist()==r["cls"]["identity"] and bool(raw[15])==old["decision"],"identity and prior "+iid)
        require(all(v[15]==bool(raw[15]) for v in r["cls"].values()),"plant rule "+iid)
        r["_mask_hist"]=histograms[iid]
    return rows


def verify(stage):
    out=stage/"output"
    proto,lock,summary=[load(out/(n+".json")) for n in ("protocol","selection","summary")]
    for n,h in summary["artifacts"].items():
        require("output/"+n in NAMES and sha(out/n)==h,"artifact "+n)
    for n in ("overall5.py","overall_rules.py"):
        require(sha(stage/n)==proto["sources"][n]==sha(HERE/n),"source "+n)
    require(sha(PREV/"extra_edited.pt")==proto["checkpoint_sha256"]==summary["checkpoint_sha256"]==
            "ba461140d3f69a518f40ef41a4b1f804b9463a33890a3477e886adf676906d97","weights")
    require(sha(SPLIT)==proto["split_sha256"]=="59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a","split")
    require(sha(out/"protocol.json")==lock["protocol_sha256"] and sha(out/"selection.json")==summary["selection_sha256"],"seal hashes")
    splits=load(SPLIT)
    dev,hold=proto["dev_ids"],proto["hold_ids"]
    require(dev==splits["dev"] and hold==splits["hold"] and len(dev)==157 and len(hold)==158 and len(set(dev+hold))==315,"partition")
    require(datetime.fromisoformat(proto["started_utc"])<=datetime.fromisoformat(lock["sealed_utc"])<=datetime.fromisoformat(summary["finished_utc"]),"timing")
    raw_ids=sorted(s.strip() for s in (DATA/"split_trainval.txt").read_text(encoding="utf-8-sig").splitlines() if s.strip())
    random.Random(42).shuffle(raw_ids)
    official=raw_ids[round(.8*len(raw_ids)):]
    require(official==summary["official_order"] and set(official)==set(dev+hold),"original validation order")
    logs=(stage/"cloud.log").read_text(encoding="utf-8").splitlines()
    marks=[i for i,line in enumerate(logs) if line.startswith("SEALED ")]
    require(len(marks)==1 and summary["selection_sha256"] in logs[marks[0]],"lock log")
    complete=[i for i,line in enumerate(logs) if line.startswith("OVERALL5_DONE ")]
    require(len(complete)==1 and complete[0]>marks[0],"completion log")
    forwards={}
    previous=-1
    for tag,n in (("tuning",157),("dev",157),("hold",158)):
        sizes=[min(n-i,8) for i in range(0,n,8)]
        actual=[(i,int(m[1]),int(m[2])) for i,s in enumerate(logs) if
                (m:=re.fullmatch(r"FORWARD "+tag+r" (\d+) (\d+)",s))]
        require([(a,b) for _,a,b in actual]==list(enumerate(np.cumsum(sizes).tolist(),start=1)),tag+" forward log")
        require(actual[0][0]>previous and (actual[-1][0]<marks[0] if tag=="tuning" else actual[0][0]>marks[0]), "batch order "+tag)
        previous=actual[-1][0]
        require(summary["forward_batch_sizes"][tag]==sizes,tag+" observed forward sizes")
        forwards[tag]=len(sizes)
    require(complete[0]>previous,"completed after hold")
    prior={}
    for tag in ("dev_verified","hold_selected"):
        prior.update({r["id"]:r for r in load(PREV/(tag+"_rows.json"))})
    hist={}
    for iid in official:
        with Image.open(DATA/"trainval/trainval_segmentations"/(iid+".png")) as im:
            arr=np.asarray(im).ravel()
            hist[iid]=np.bincount(arr[arr!=255],minlength=21).tolist()
    tuning=read_split_rows(out,"tuning",dev,prior,hist)
    selected={}
    for task,grid in proto["grid"].items():
        scores={}
        require(grid[0]=="identity" and len(set(grid))==len(grid),"grid "+task)
        for k in grid:
            result=SCORERS[task](tuning,k)
            equal(result,lock["components"][task][k],task+" "+k)
            scores[k]=result[METRICS[task]]
        selected[task]=next(k for k in grid if scores[k]>=max(scores.values())-1e-12)
    require(selected==summary["selected"]==lock["selected"],"independent selection")
    rows_dev=read_split_rows(out,"dev",dev,prior,hist)
    rows_hold=read_split_rows(out,"hold",hold,prior,hist)
    for a,b in zip(tuning,rows_dev):
        for task in selected:
            require(all(a[task][k]==b[task][k] for k in (selected[task],"identity")),"dev repeat "+task)
    joined={r["id"]:r for r in rows_dev+rows_hold}
    checks={}
    for name,rows in [("dev",rows_dev),("hold",rows_hold),("all",[joined[i] for i in official])]:
        for mode,recipe in (("incumbent",IDENTITY),("selected",selected)):
            result=score(rows,recipe)
            equal(result,summary["scores"][name][mode],name+" "+mode)
        inc,sel=[summary["scores"][name][k] for k in ("incumbent","selected")]
        checks[name]={metric:sel[metric]-inc[metric] for metric in ("macro_f1","mAP50","mIoU","mean")}
        require(inc["plant"]==sel["plant"],"plant accounting "+name)
        if name!="all":
            prior_scores=(load(PREV/"selection.json")["verified_development"] if name=="dev" else
                          load(PREV/"final.json")["hold"]["selected"])
            require(all(abs(inc[k]-prior_scores["tasks"][k])<=2e-6 for k in ("macro_f1","mAP50","mIoU","mean")),name+" prior scores")
    return {"selected":selected,"output_sha256":sha(out/"summary.json"),"forward_batch_counts":forwards,
            "number_of_backbone_calls":sum(forwards.values()),"sources":proto["sources"],
            "counts":{"dev":157,"hold":158,"all":315},"delta":checks,
            "classification_plant_flips_dev":0,"classification_plant_flips_hold":0,
            "recomputed":"Ordered all-point detection AP, class F1 and nonvoid segmentation unions from per-image records."}


def main():
    archive=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"retrieved.zip"
    with tempfile.TemporaryDirectory(prefix="overall5_verify_",dir=COURSE) as temp:
        stage=Path(temp)/"delivery"
        stage.mkdir()
        extract(archive,stage)
        checked=verify(stage)
        checked["archive_sha256"]=sha(archive)
        (stage/"verification.json").write_text(json.dumps(checked,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        if TARGET.exists():
            for f in stage.rglob("*"):
                if f.is_file():
                    dest=TARGET/f.relative_to(stage)
                    require(dest.is_file() and sha(dest)==sha(f),"conflicting prior delivery "+str(dest))
        else:
            stage.rename(TARGET)
    print(TARGET/"verification.json")


if __name__=="__main__":
    main()
