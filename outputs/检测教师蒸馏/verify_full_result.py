"""Read-only QA of the full-1258 pure-FCOS experiment; print a JSON receipt."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


CLASSES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
PRETRAIN = "3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81"
SPLIT = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
EPOCH21 = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
MODELS = ("old_teacher","A0_native","A0_joint","raw_epoch21","epoch18","epoch20","best")
PARTS = ("all","tiny","crowded")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def ids_sha(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def near(actual, expected, what, tol=1e-5):
    check(math.isfinite(float(actual)) and abs(float(actual)-float(expected))<=tol,
          f"{what}: received {actual}, expected {expected}")


def match_local(pred, truth):
    """Same-class highest IoU, one use per GT; stable score ties keep row order."""
    boxes=np.asarray(pred["boxes"],dtype=np.float64).reshape(-1,4)
    labels=np.asarray(pred["labels"],dtype=int)
    scores=np.asarray(pred["scores"],dtype=np.float64)
    gt=np.asarray(truth["boxes"],dtype=np.float64).reshape(-1,4)
    ys=np.asarray(truth["labels"],dtype=int)
    check(len(labels)==len(boxes)==len(scores)<=100 and np.isfinite(boxes).all() and np.isfinite(scores).all(),
          "Invalid prediction arrays")
    check(((labels>=1)&(labels<=20)).all() and ((scores>=0)&(scores<=1)).all(), "Invalid class or probability")
    inter=(np.minimum(boxes[:,None,2:],gt[None,:,2:])-np.maximum(boxes[:,None,:2],gt[None,:,:2])).clip(0).prod(2)
    areas=(boxes[:,2:]-boxes[:,:2]).prod(1)
    garea=(gt[:,2:]-gt[:,:2]).prod(1)
    iou=inter / (areas[:,None]+garea[None,:]-inter).clip(1e-9)
    hits=np.full(len(scores),-1,dtype=int)
    used=set()
    for j in np.argsort(-scores,kind="stable"):
        options=np.flatnonzero(ys==labels[j])
        if len(options):
            k=int(options[np.argmax(iou[j,options])])
            if k not in used and iou[j,k]>=.5:
                used.add(k)
                hits[j]=k
    return labels,scores,hits


def independently_score(records,name):
    rankings=[[] for _ in CLASSES]
    counts=np.zeros((20,7),dtype=int)  # GT,TP,FP,tiny GT,tiny TP,crowded GT,crowded TP
    sets={group:set() for group in PARTS}
    for r in records:
        canonical=r["gt"]
        gboxes=np.asarray(canonical["boxes"],np.float32).reshape(-1,4)
        ys=np.asarray(canonical["labels"],dtype=int)
        areas=(gboxes[:,2:]-gboxes[:,:2]).prod(1)
        overlap=(np.minimum(gboxes[:,None,2:],gboxes[None,:,2:])-np.maximum(gboxes[:,None,:2],gboxes[None,:,:2])).clip(0).prod(2)
        np.fill_diagonal(overlap,0)
        tiny=areas/math.prod(r["size"])<.01
        crowd=np.any(overlap>=.5*areas[:,None],axis=1)
        truth=r["teacher_gt"] if name in ("epoch18","epoch20","best","old_teacher") else canonical
        check(truth["labels"]==canonical["labels"] and np.allclose(truth["boxes"],canonical["boxes"],atol=.05,rtol=0),
              f"Ground truth changed across models on {r['id']}")
        preds=r["predictions"][name]
        labels,scores,matches=match_local(preds,truth)
        for j,c in enumerate(ys):
            counts[c-1,[0,3,5]] += [1,int(tiny[j]),int(crowd[j])]
        for c,score,j in zip(labels,scores,matches):
            rankings[c-1].append((float(score),j>=0))
            if score<.5:
                continue
            if j<0:
                counts[c-1,2]+=1
            else:
                counts[c-1,[1,4,6]] += [1,int(tiny[j]),int(crowd[j])]
                for group,active in zip(PARTS,(True,tiny[j],crowd[j])):
                    if active:
                        sets[group].add((r["id"],int(j)))
    ap=[]
    for i,ranking in enumerate(rankings):
        ranking.sort(key=lambda item:-item[0])
        tp=np.cumsum([v for _,v in ranking])
        precision=tp/np.arange(1,len(tp)+1)
        monotone=np.maximum.accumulate(precision[::-1])[::-1]
        ap.append(float(np.dot(np.diff(np.r_[0,tp]),monotone)*100/counts[i,0]) if counts[i,0] else 0.)
    return counts,ap,sets


def verify_metrics(stat,counts,aps):
    def row(obj,c):
        expected=dict(all_total=c[0],all_hits=c[1],TP=c[1],FP=c[2],FN=c[0]-c[1],
                      tiny_total=c[3],tiny_hits=c[4],crowded_total=c[5],crowded_hits=c[6])
        for key,val in expected.items():
            check(obj[key]==val,f"Incorrect {key}: {obj[key]} vs {val}")
    row(stat,counts.sum(0))
    for i,cls in enumerate(CLASSES):
        byclass=stat["per_class"][cls]
        row(byclass,counts[i])
        near(byclass["ap50"],aps[i],f"AP50/{cls}")
    near(stat["map50"],np.mean(aps),"mAP50")


def verify(root,prior,require_ledger=False,require_checkpoints=False):
    old=read(prior/"compare_val315.json")
    result=read(root/"eval_full.json")
    report=read(root/"report.json")
    hist=read(root/"history.json")
    split=read(root/"split.json")
    check(sha(root/"split.json")==sha(prior/"split.json")==SPLIT,"Unexpected canonical split file SHA")
    train,val=split["train"],split["validation"]
    check(len(train)==len(set(train))==1258 and len(val)==len(set(val))==315 and not set(train).intersection(val),
          "Invalid 1258/315 split")
    check(set(split["teacher_train"])|set(split["teacher_dev"])==set(train)
          and len(set(split["teacher_train"]))==1058 and len(set(split["teacher_dev"]))==200,
          "Previous inner split inconsistent")
    check(ids_sha(val)==old["ids_sha256"],"Validation order differs from prior evaluation")
    config=report["config"]
    old_cfg=read(prior/"teacher_config.json")["profile"]["config"]
    fixed={"batch":4,"accum":1,"val_batch":4,"canvas":640,"seed":42,"lr_backbone":5e-5,
           "lr_detection":3e-4,"weight_decay":.05,"warmup_epochs":1.,"eval_every":2,
           "training_precision":"fp16 AMP","eval_precision":"fp32","pretrained_sha256":PRETRAIN}
    for key,v in fixed.items():
        check(config[key]==v==old_cfg[key],f"Teacher protocol drift: {key}")
    check(config["epochs"]==20 and config["train_images"]==1258 and config["dev_images"]==315,
          "Incorrect train/eval size or epoch budget")
    check(config["train_ids_sha256"]==ids_sha(train) and config["validation_ids_sha256"]==ids_sha(val)
          and config["split_sha256"]==SPLIT,"Training provenance hashes differ from split")
    check(report["pure_detection"] is True and set(report["model_state_prefix_counts"])=={"backbone","detection"}
          and min(report["model_state_prefix_counts"].values())>0,"Model includes unexpected state prefixes")
    check(sha(root/"history.json")==report["history_sha256"], "Training history SHA mismatch")
    check([r["epoch"] for r in hist]==list(range(1,21)), "Incomplete history")
    val_rows=[r for r in hist if "dev" in r]
    check([r["epoch"] for r in val_rows]==list(range(2,21,2)),"Expected validation at even epochs 2–20")
    for r in hist:
        tr=r["train"]
        check(tr["images"]==1258 and tr["optimizer_steps"]>0 and tr["amp_skipped_steps"]>=0 and
              tr["optimizer_steps"]+tr["amp_skipped_steps"]==315,"Invalid exposure or optimizer schedule")
        check(set(tr["loss"])=={"focal","giou","centerness"} and all(math.isfinite(v) for v in tr["loss"].values()),
              "Unexpected loss or nonfinite loss")
    for r in val_rows:
        dev=r["dev"]
        check(dev["images"]==315 and dev["tiny_total"]==53 and 0<=dev["tiny_hits"]<=53 and
              len(dev["per_class_ap50"])==20 and all(0<=v<=100 for v in dev["per_class_ap50"]),
              "Incorrect validation metric grid")
        near(dev["map50"],np.mean(dev["per_class_ap50"]),"Validation AP aggregation")
    best=max(val_rows,key=lambda r:(r["dev"]["map50"],r["dev"]["tiny_hits"],-r["epoch"]))["epoch"]
    check(best==report["best_epoch"]==result["best_epoch"],"Incorrect validation-selected checkpoint")
    check(set(result["models"])==set(MODELS),"Expected seven comparison columns")
    hashes=result["hashes"]
    for key,path in (("old_summary",prior/"compare_val315.json"),("training_report",root/"report.json"),
                     ("split",root/"split.json"),("instances_csv",root/"eval_full_instances.csv")):
        check(sha(path)==hashes[key],f"Archived SHA mismatch: {key}")
    check(hashes["old_ledger"]==old["sha256"]["ledger"] and hashes["raw_epoch21_checkpoint"]==EPOCH21,
          "Wrong prior ledger or native epoch-21 model")
    for label,ref in (("old_teacher","teacher_native"),("A0_native","A0_native"),("A0_joint","A0_joint")):
        a,b=result["models"][label],old["models"][ref]
        for key in ("map50","TP","FP","FN","tiny_hits","crowded_hits"):
            near(a[key],b[key],label+"/"+key)
        for cls in CLASSES:
            near(a["per_class"][cls]["ap50"],b["per_class"][cls]["ap50"],label+"/"+cls)
    for label,epoch in (("epoch18",18),("epoch20",20),("best",best)):
        dev=hist[epoch-1]["dev"]
        stat=result["models"][label]
        near(stat["map50"],dev["map50"],label+"/training validation",.001)
        check(stat["tiny_hits"]==dev["tiny_hits"],"Tiny counts disagree on replay")
        cp=report["checkpoints"][label]
        check(cp["epoch"]==epoch and cp==result["checkpoints"][label],f"Checkpoint provenance mismatch: {label}")
    return _verify_artifacts(root,result,report,val,require_ledger,require_checkpoints)


def _verify_artifacts(root,result,report,val,require_ledger,require_checkpoints):
    models=result["models"]
    best=result["best_epoch"]
    expected_alias={"best":f"epoch{best}"} if best in (18,20) else {}
    check(result["aliases"]==expected_alias,"Wrong same-checkpoint alias")
    check(result["forwards"]=={k:315 if k in ("raw_epoch21","epoch18","epoch20","best") and k not in expected_alias else 0
          for k in MODELS},"Incorrect forward grid")
    check(result["ids_sha256"]==ids_sha(val) and result["original_view"] is True and result["precision"]=="FP32"
          and result["images"]==315 and result["gt_instances"]==676 and result["train_images"]==1258,
          "Unexpected evaluation protocol")
    check(report["config"]["selection"]==["map50","tiny_hits","earliest_epoch"] and
          report["config"]["selection_split"]=="course_validation","Checkpoint selection differs from protocol")
    check(result["hashes"]["pretrained"]==PRETRAIN and result["hashes"]["history"]==report["history_sha256"],
          "Wrong initialization/history provenance")
    with (root/"eval_full_instances.csv").open("rt",encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    keys=[(r["image_id"],int(r["gt_index"])) for r in rows]
    check(len(rows)==len(set(keys))==676 and list(dict.fromkeys(i for i,_ in keys))==val,
          "Exported object count or image order differs")
    for iid in val:
        idx=[k for i,k in keys if i==iid]
        check(idx==list(range(len(idx))),"Missing or reordered XML object index")
    flags={"all":set(keys),**{g:{k for r,k in zip(rows,keys) if r[g].lower()=="true"} for g in PARTS[1:]}}
    check([len(flags[g]) for g in PARTS]==[676,53,164],"Incorrect instance subsets")
    hits={}
    for m in MODELS:
        stat=models[m]
        hits[m]={k for r,k in zip(rows,keys) if int(r[m+"_hit"])==1}
        for r in rows:
            hit=int(r[m+"_hit"]); score=r[m+"_matched_score"]
            check(hit in (0,1) and ((hit and .5<=float(score)<=1.) or (not hit and not score)),
                  f"Invalid confidence or match in {m}")
        pc=stat["per_class"]
        check(set(pc)==set(CLASSES),"Missing VOC class")
        for cls in CLASSES:
            sub={k for r,k in zip(rows,keys) if r["class_name"]==cls}
            d=pc[cls]
            for g in PARTS:
                check(len(sub&flags[g])==d[g+"_total"] and len(hits[m]&sub&flags[g])==d[g+"_hits"],
                      f"CSV/class subset mismatch: {m}/{cls}/{g}")
            check(d["TP"]==d["all_hits"] and d["FN"]==d["all_total"]-d["TP"] and d["FP"]>=0,
                  "Inconsistent class counts")
        near(stat["map50"],np.mean([pc[c]["ap50"] for c in CLASSES]),f"{m} class AP mean")
        for key in ("TP","FP","FN","all_hits","all_total","tiny_hits","tiny_total","crowded_hits","crowded_total"):
            check(stat[key]==sum(pc[c][key] for c in CLASSES),"Counts do not add up")
    comparisons={(a,b) for a in ("epoch18","epoch20","best") for b in ("old_teacher","A0_native","A0_joint","raw_epoch21")}
    comparisons.update({("epoch20","epoch18"),("best","epoch18"),("best","epoch20")})
    check(result["paired"].keys()=={f"{a}_vs_{b}" for a,b in comparisons},"Missing paired comparison")
    for a,b in comparisons:
        p=result["paired"][f"{a}_vs_{b}"]
        for g in PARTS:
            for key,delta in (("gained",hits[a]-hits[b]),("lost",hits[b]-hits[a])):
                expected=delta&flags[g]
                found=p[g][key+"_ids"]
                check(len(expected)==p[g][key]==len(found) and expected=={tuple(x) for x in found},
                      "Paired XML-index changes do not reproduce")
    ledger=root/"eval_full.jsonl.gz"
    if ledger.exists():
        check(sha(ledger)==result["hashes"]["ledger"],"Ledger hash mismatch")
        with gzip.open(ledger,"rt",encoding="utf-8") as f:
            records=[json.loads(line) for line in f]
        check([r["id"] for r in records]==val,"Incorrect ledger order")
        for m in MODELS:
            source=expected_alias.get(m,m)
            cnt,ap,per_image=independently_score(records,source)
            verify_metrics(models[m],cnt,ap)
            for g in PARTS:
                check(per_image[g]==(hits[m]&flags[g]),f"Ledger/CSV match mismatch: {m}/{g}")
    else:
        check(not require_ledger,"Full prediction ledger required")
    tensor_checks={}
    for m in ("epoch18","epoch20","best"):
        ref=report["checkpoints"][m]; path=root/ref["file"]
        check(ref["file"]==f"{m}.pth","Unexpected checkpoint filename")
        if not path.exists():
            check(not require_checkpoints,f"Missing {m} checkpoint")
            tensor_checks[m]="not present in this archive"
            continue
        import torch
        check(sha(path)==ref["sha256"],f"{m} file SHA mismatch")
        cp=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        check(cp["epoch"]==ref["epoch"] and cp["config"]==report["config"],"Wrong checkpoint epoch or config")
        prefixes={}
        for key in cp["model"]:
            group=key.split(".",1)[0]
            prefixes[group]=prefixes.get(group,0)+1
        check(prefixes==report["model_state_prefix_counts"],f"Unexpected actual state prefixes in {m}")
        tensor_checks[m]={"sha256":ref["sha256"],"state_prefix_counts":prefixes}
    old=models["old_teacher"]["map50"]
    return dict(passed=True,train_ids=1258,validation_ids=315,training_epochs=20,evaluation_epochs=list(range(2,21,2)),
                last_epoch=20,fixed_epoch20_map50=models["epoch20"]["map50"],fixed_epoch18_map50=models["epoch18"]["map50"],
                validation_selected_epoch=best,validation_selected_map50=models["best"]["map50"],old_teacher_map50=old,
                fixed18_minus_old18_pp=models["epoch18"]["map50"]-old,fixed20_minus_old18_pp=models["epoch20"]["map50"]-old,
                counts_verified_from_csv=True,paired_tables_verified=len(comparisons),
                ledger_ap_independently_recomputed=ledger.is_file(),actual_checkpoints=tensor_checks,
                note="Epoch 20 is fixed in advance. The best epoch was selected on these same 315 images. The old teacher was selected on its separate 200-image development split; training exposures and optimizer-step counts differ.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--prior",type=Path,help="Previous run directory containing compare_val315.json and teacher_config.json")
    cli.add_argument("--require-ledger",action="store_true")
    cli.add_argument("--require-checkpoints",action="store_true")
    args=cli.parse_args()
    prior=args.prior
    if prior is None:
        if (args.root.parent/"compare_val315.json").exists():
            prior=args.root.parent
        else:
            prior=Path(__file__).resolve().parent/"CloudStudio_T4"
    print(json.dumps(verify(args.root,prior,args.require_ledger,args.require_checkpoints),indent=2,ensure_ascii=False,allow_nan=False))
