"""Original-view FP32 detection comparison on the original course validation split."""
import argparse
import csv
import gc
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from dev_native import DEFAULT_WINNER, same_gt
from evidence import match_instances, _points512


HERE=Path(__file__).resolve().parent
TEACHER_SHA="3705d0566c08a4953f96b7e7748c15978ccebe400307e7f8ef5c81f57a978721"
SPLIT_SHA="c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
MODELS=("A0_native","A0_joint","teacher_native")
PAIRS=(("A0_joint","A0_native"),("teacher_native","A0_native"),("teacher_native","A0_joint"))


def require(value,message):
    if not value: raise ValueError(message)


def raw_dict(item):
    return {k:item[k].detach().cpu().tolist() for k in ("boxes","labels","scores")}


def batches(ds,size):
    for start in range(0,len(ds),size):
        samples=[ds[i] for i in range(start,min(len(ds),start+size))]
        yield samples,torch.stack([s["image"] for s in samples]).cuda(),[s["geometry"] for s in samples]


@torch.inference_mode()
def run_a0(w,model,ds,cfg):
    joint_rows=[];ledger=[]
    for samples,x,geom in batches(ds,6):
        out=model(x,geom)
        raw=model.heads.predict(out,geom,class_threshold=cfg["class_threshold"],
                                score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        for i,(sample,p,g) in enumerate(zip(samples,raw,geom)):
            q=w.apply_selected(p,out["segmentation"][i],g,w.RULE)
            joint=w.row_record(sample,q)
            joint_rows.append(joint)
            native=raw_dict(p)
            require(same_gt(native,joint["pred"]),"Joint inference altered candidate boxes or classes")
            ledger.append(dict(id=sample["image_id"],size=list(sample["original_size"]),gt=joint["gt"],
                points_512=_points512(sample,model.heads.detection.boundaries),A0_native=native,A0_joint=joint["pred"],
                joint_class_labels=joint["y"],joint_class_present=joint["cls"],joint_cm=joint["cm"]))
    return ledger,w.summarize(joint_rows)


@torch.inference_mode()
def run_teacher(model,ds,cfg,ledger):
    index=0
    for samples,x,geom in batches(ds,4):
        out=model(x)
        raw=model.detection.predict(out,geom,score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        for sample,p in zip(samples,raw):
            row=ledger[index];index+=1
            gt={k:sample["original_"+k].tolist() for k in ("boxes","labels")}
            require(sample["image_id"]==row["id"] and same_gt(gt,row["gt"]),"Teacher/A0 image or GT mismatch")
            row["teacher_gt"]=gt
            row["teacher_native"]=raw_dict(p)
    require(index==len(ledger),"Incomplete teacher forwards")


def subset_flags(boxes,size):
    # Use the same FP32 box geometry and arithmetic as the original 512 evaluation.
    b=np.asarray(boxes,np.float32).reshape(-1,4)
    area=(b[:,2:]-b[:,:2]).prod(1)
    overlap=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])).prod(2)
    np.fill_diagonal(overlap,0)
    return area/math.prod(size)<.01,np.any(overlap >= .5*area[:,None],axis=1)


def counts():
    return dict(all_hits=0,all_total=0,tiny_hits=0,tiny_total=0,crowded_hits=0,crowded_total=0,FP=0)


def summarize(w,ledger,classes):
    stats={m:counts() for m in MODELS}
    classes_stats={m:{c:counts() for c in classes} for m in MODELS}
    rows=[]
    paired={f"{a}_vs_{b}":{g:{"gained":0,"lost":0,"gained_with_points_512":0,"lost_with_points_512":0}
                           for g in ("all","tiny","crowded")} for a,b in PAIRS}
    for r in ledger:
        tiny,crowd=subset_flags(r["gt"]["boxes"],r["size"])
        matches={}
        for m in MODELS:
            p=r[m]
            gt=r["teacher_gt"] if m=="teacher_native" else r["gt"]
            hit=matches[m]=match_instances(p,gt)
            used=set(hit.values())
            for i,(score,label) in enumerate(zip(p["scores"],p["labels"])):
                if score>=.5 and i not in used:
                    stats[m]["FP"]+=1
                    classes_stats[m][classes[label-1]]["FP"]+=1
        for j,label in enumerate(r["gt"]["labels"]):
            cls=classes[label-1]
            item=dict(image_id=r["id"],gt_index=j,class_name=cls,tiny=bool(tiny[j]),crowded=bool(crowd[j]),
                      points_512=r["points_512"][j])
            for m in MODELS:
                pred_index=matches[m].get(j)
                item[m+"_hit"]=int(pred_index is not None)
                item[m+"_matched_score"]=r[m]["scores"][pred_index] if pred_index is not None else None
            rows.append(item)
            for g,sel in (("all",True),("tiny",tiny[j]),("crowded",crowd[j])):
                if not sel: continue
                for m in MODELS:
                    for d in (stats[m],classes_stats[m][cls]):
                        d[g+"_total"]+=1;d[g+"_hits"]+=item[m+"_hit"]
                for a,b in PAIRS:
                    delta=item[a+"_hit"]-item[b+"_hit"]
                    if delta:
                        z=paired[a+"_vs_"+b][g]
                        direction="gained" if delta>0 else "lost"
                        z[direction]+=1
                        z[direction+"_with_points_512"]+=int(item["points_512"]>0)
    for m in MODELS:
        truth_key="teacher_gt" if m=="teacher_native" else "gt"
        gt=[{k:np.asarray(v) for k,v in r[truth_key].items()} for r in ledger]
        pred=[{k:np.asarray(v) for k,v in r[m].items()} for r in ledger]
        ap,aps=w.detection_map(pred,gt)
        stats[m]["map50"]=100*float(ap)
        for i,c in enumerate(classes): classes_stats[m][c]["ap50"]=100*float(aps[i])
        for d in (stats[m],*classes_stats[m].values()):
            d["TP"]=d["all_hits"];d["FN"]=d["all_total"]-d["TP"]
            d["predictions_above_threshold"]=d["TP"]+d["FP"]
            d["precision_pct"]=100*d["TP"]/(d["TP"]+d["FP"]) if d["TP"]+d["FP"] else None
            d["recall_pct"]=100*d["TP"]/d["all_total"] if d["all_total"] else None
        stats[m]["per_class"]=classes_stats[m]
    return stats,paired,rows


def main(args):
    sys.path.insert(0,os.environ["WSP_BASE_CODE"])
    import run_wsp as w
    from pilot_data import digest_ids
    from run_pilot import WINNER,RULES
    from teacher import Teacher
    from voc_heads import VOC_CLASSES
    root=args.run_dir; thpath=root/"teacher/best.pth"; read=lambda p: json.loads(p.read_bytes())
    splitpath=root/"split.json";split=read(splitpath)
    train,ids=w.split_ids(w.DATA,42,.8)
    course_ids=(next(w.PROJECT.glob("*Cloud Studio*"))/"val_ids.txt").read_text(encoding="utf-8-sig").split()
    require(w.sha(splitpath)==SPLIT_SHA and ids==split["validation"]==course_ids and train==split["train"] and
            len(ids)==len(set(ids))==315 and len(train)==len(set(train))==1258 and not (set(ids)&set(train)),
            "Original course validation split mismatch")
    fit,dev=split["teacher_train"],split["teacher_dev"]
    require(len(fit)==1058 and len(dev)==200 and not(set(fit)&set(dev)) and set(fit+dev)==set(train),
            "Teacher training or model-selection split overlaps the course validation split")
    refs=read(root/"teacher_native_comparison.json")["sha256"]
    require(w.sha(args.winner)==WINNER==refs["A0_checkpoint"] and w.sha(thpath)==TEACHER_SHA==refs["teacher_checkpoint"]
            and w.sha(w.RULE_PATH/"overall_rules.py")==RULES,"Wrong A0, teacher, or joint rules")
    histpath=root/"teacher/history.json";history=read(histpath)
    require(w.sha(histpath)==refs["teacher_history"],"Unexpected teacher history")
    best=max((r for r in history if "dev" in r),key=lambda r:(r["dev"]["tiny_hits"],r["dev"]["map50"]))
    require(best["epoch"]==18,"Teacher epoch locked on the 200-image development split differs")
    torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    cp=w.load_checkpoint(args.winner);cfg=cp["args"]
    require(cfg["canvas"]==512 and cfg["score_threshold"]==.05 and cfg["nms_iou"]==.6 and cp["joint_recipe"]==w.RULE,
            "Unexpected A0 configuration")
    model=w.checked_model(cp["model"]);del cp
    dataset=lambda canvas:w.VOCMultiTask(w.DATA,ids,False,canvas=canvas,with_original=True)
    ledger,joint=run_a0(w,model,dataset(512),cfg)
    require([r["id"] for r in ledger]==ids,"A0 forward order mismatch")
    del model;gc.collect();torch.cuda.empty_cache()
    ref=read(root/"A0.json")["metrics"]
    require(all(abs(joint[k]-ref[k])<.001 for k in ("macro_f1","map50","miou","mean")) and
            abs(joint["mean"]-85.48324948470803)<.001 and joint["targets"]["crowd_detect"]==[79,164]
            and joint["targets"]["tiny_detect"]==[12,53],"A0 315-image reference did not reproduce")
    print("A0_REPRODUCED",joint["mean"],flush=True)
    tcp=torch.load(thpath,map_location="cpu",weights_only=True,mmap=True)
    require(tcp["epoch"]==best["epoch"] and tcp["metrics"]==best["dev"] and tcp["config"]["split_sha256"]==SPLIT_SHA
            and tcp["config"]["canvas"]==640,"Teacher checkpoint metadata mismatch")
    teacher=Teacher(pretrained=None).cuda().float().eval().requires_grad_(False)
    teacher.load_state_dict(tcp["model"],strict=True);del tcp
    run_teacher(teacher,dataset(640),cfg,ledger)
    del teacher
    metrics,paired,rows=summarize(w,ledger,list(VOC_CLASSES))
    require(len(rows)==676 and metrics["A0_joint"]["crowded_hits"]==79 and metrics["A0_joint"]["tiny_hits"]==12
            and abs(metrics["A0_joint"]["map50"]-joint["map50"])<1e-8,"Detection evidence failed independent A0 checks")
    outfile=root/"compare_val315.jsonl.gz"; tmp=outfile.with_suffix(".partial")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=3) as f:
        for r in ledger: f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(outfile)
    csvpath=root/"compare_val315_instances.csv"; tmp=csvpath.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(csvpath)
    result=dict(split="course_validation",images=len(ledger),gt_instances=len(rows),ids_sha256=digest_ids(ids),
                teacher_train_overlap=0,teacher_dev_overlap=0,teacher_epoch=best["epoch"],
                teacher_selection_split="teacher_dev",forwards={"A0_512":len(ids),"teacher_640":len(ids)},
                precision="FP32",view="original",fixed_score_min=.5,match_iou_min=.5,nms_iou=.6,
                native_score_threshold_exclusive=.05,max_output_boxes=100,
                ap_definition="All exported detections, classwise VOC all-points AP at IoU .50; percent.",
                A0_joint_three_task=joint,models=metrics,paired=paired,
                sha256=dict(A0_checkpoint=WINNER,teacher_checkpoint=TEACHER_SHA,split=SPLIT_SHA,
                            teacher_history=w.sha(histpath),joint_rules=RULES,ledger=w.sha(outfile),instances_csv=w.sha(csvpath)),
                comparison_note="Previously selected models. No fitting, gate decisions or checkpoint selection use these 315 records in this comparison.")
    w.save_json(root/"compare_val315.json",result)
    print("VAL315_DONE", {m:(v["map50"],v["tiny_hits"],v["crowded_hits"],v["FP"]) for m,v in metrics.items()},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir",type=Path,default=HERE/"run")
    cli.add_argument("--winner",type=Path,default=DEFAULT_WINNER)
    main(cli.parse_args())
