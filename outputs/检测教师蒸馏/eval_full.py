"""Reproduce the 315-image native detection comparison for one full-course FCOS training run."""
import argparse
import csv
import gc
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from compare_val315 import batches,counts,raw_dict,require,same_gt,subset_flags,SPLIT_SHA,TEACHER_SHA
from evidence import match_instances
from teacher import PRETRAINED_SHA,Teacher,sha

HERE=Path(__file__).resolve().parent
OLD_LEDGER_SHA="61c707f593fbd1c1c77915b2e956f1b60f10f399f51c5c588b8c42b7d672ecb1"
OLD_JSON_SHA="b112ea6c186f9f6ca2ccb7b377baa555ac5325f0b86458736531d360b96d9f6a"
RAW_SHA="0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
MODELS=("old_teacher","A0_native","A0_joint","raw_epoch21","epoch18","epoch20","best")
NEW=("epoch18","epoch20","best")
LABEL={"old_teacher":"旧教师，1,058 张训练／第 18 轮","A0_native":"A0 原生检测","A0_joint":"A0 联合检测",
       "raw_epoch21":"原始第 21 轮多任务权重／原生检测","epoch18":"全量教师／第 18 轮",
       "epoch20":"全量教师／第 20 轮","best":"全量教师／验证 mAP50 选轮"}


def read(path):
    return json.loads(path.read_bytes())


def gt_key(arm):
    return "teacher_gt" if arm in (*NEW,"old_teacher") else "gt"


def metrics(w,ledger,model_key,source,classes):
    pred=[r["predictions"][source] for r in ledger]
    truth=[r[gt_key(model_key)] for r in ledger]
    array=lambda d:{k:np.asarray(v) for k,v in d.items()}
    ap,per_class=w.detection_map([array(p) for p in pred],[array(t) for t in truth])
    total=counts();pc={c:counts() for c in classes}
    matched=[]
    for r,p,gt in zip(ledger,pred,truth):
        hits=match_instances(p,gt);matched.append(hits);used=set(hits.values())
        tiny,crowd=subset_flags(r["gt"]["boxes"],r["size"])
        for j,c in enumerate(gt["labels"]):
            for dest in (total,pc[classes[c-1]]):
                for tag,keep in (("all",True),("tiny",tiny[j]),("crowded",crowd[j])):
                    if keep:
                        dest[tag+"_total"]+=1
                        dest[tag+"_hits"]+=int(j in hits)
        for j,(score,c) in enumerate(zip(p["scores"],p["labels"])):
            if score>=.5 and j not in used:
                total["FP"]+=1;pc[classes[c-1]]["FP"]+=1
    for d in (total,*pc.values()):
        d["TP"]=d["all_hits"];d["FN"]=d["all_total"]-d["TP"]
        pred_count=d["TP"]+d["FP"];d["predictions_above_threshold"]=pred_count
        d["precision_pct"]=100*d["TP"]/pred_count if pred_count else None
        d["recall_pct"]=100*d["TP"]/d["all_total"] if d["all_total"] else None
    for c,v in zip(classes,per_class):pc[c]["ap50"]=100*float(v)
    total["map50"]=100*float(ap);total["per_class"]=pc
    return total,matched


def paired(ledger,matches,aliases,classes):
    pairs=[(new,ref) for new in NEW for ref in ("old_teacher","A0_native","A0_joint","raw_epoch21")]
    pairs.extend((("epoch20","epoch18"),("best","epoch18"),("best","epoch20")))
    stats={f"{a}_vs_{b}":{g:{"gained_ids":[],"lost_ids":[]} for g in ("all","tiny","crowded")} for a,b in pairs}
    instances=[]
    for idx,r in enumerate(ledger):
        tiny,crowd=subset_flags(r["gt"]["boxes"],r["size"])
        for j,c in enumerate(r["gt"]["labels"]):
            row={"image_id":r["id"],"gt_index":j,"class_name":classes[c-1],"tiny":bool(tiny[j]),"crowded":bool(crowd[j]),
                 "points_512":r["points_512"][j],"gt_box_xyxy":json.dumps(r["gt"]["boxes"][j])}
            for m in MODELS:
                px=matches[m][idx].get(j)
                row[m+"_hit"]=int(px is not None)
                row[m+"_matched_score"]=r["predictions"][aliases.get(m,m)]["scores"][px] if px is not None else None
            for a,b in pairs:
                after,before=row[a+"_hit"],row[b+"_hit"]
                if after==before:continue
                label="gained_ids" if after else "lost_ids"
                for group,yes in (("all",True),("tiny",tiny[j]),("crowded",crowd[j])):
                    if yes:stats[f"{a}_vs_{b}"][group][label].append([r["id"],j])
            instances.append(row)
    for p in stats.values():
        for group in p.values():
            group.update(gained=len(group["gained_ids"]),lost=len(group["lost_ids"]))
    return stats,instances


@torch.inference_mode()
def forward(model,ds,ledger,name,teacher,batch):
    n=0
    for samples,x,geom in batches(ds,batch):
        if teacher:
            head=model.detection;outputs=model(x)
        else:
            head=model.heads.detection;outputs=head(model.backbone(x))
        detections=head.predict(outputs,geom,score_threshold=.05,nms_iou=.6)
        for s,p in zip(samples,detections):
            r=ledger[n];n+=1
            target={k:s["original_"+k].tolist() for k in ("boxes","labels")}
            require(s["image_id"]==r["id"] and same_gt(target,r[gt_key(name)]),f"{name} GT/order mismatch")
            r["predictions"][name]=raw_dict(p)
    require(n==len(ledger)==315,f"Incomplete forward for {name}")


def checkpoint(root,name,record,aliases,train,ids,split_sha,history,digest):
    path=root/record["file"]
    require(path.parent.resolve()==root.resolve() and path.is_file() and sha(path)==record["sha256"],f"{name} bad checkpoint/path")
    cp=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    cfg=cp["config"];epoch=record["epoch"]
    require(cp["epoch"]==epoch and cfg["epochs"]==20 and cfg["canvas"]==640 and cfg["train_images"]==1258
            and cfg["dev_images"]==315 and cfg["split_sha256"]==split_sha and cfg["pretrained_sha256"]==PRETRAINED_SHA
            and cfg["train_ids_sha256"]==digest(train) and cfg["validation_ids_sha256"]==digest(ids)
            and cp["metrics"]==history[epoch-1]["dev"],f"{name} training provenance mismatch")
    if name in aliases:
        prior=aliases[name]
        old=torch.load(root/(prior+".pth"),map_location="cpu",weights_only=True,mmap=True)
        require(old["model"].keys()==cp["model"].keys() and all(torch.equal(old["model"][k],v) for k,v in cp["model"].items()),
                "Best checkpoint has same epoch but different weights")
    return cp


def write_report(root,result):
    models=result["models"];ap=lambda m:models[m]["map50"]
    lines=["# FCOS 使用全部 1,258 张训练图后的检测结果","",
        "旧教师从训练池中留出 200 张用于选轮，实际用 1,058 张训练。新教师只训练一次，使用全部 1,258 张。两者在相同的 315 张验证图上比较，"
        "均采用 640 输入、FP32、单次原图推理、原生 FCOS 输出。A0 与原始第 21 轮多任务模型采用 512 输入。",
        "",f"固定第 18 轮时，新教师 mAP50 为 **{ap('epoch18'):.4f}%**，旧教师为 **{ap('old_teacher'):.4f}%**，"
        f"差值为 **{ap('epoch18')-ap('old_teacher'):+.4f}** 个百分点。"
        f"新训练在偶数轮评估，按验证 mAP50 选出第 {result['best_epoch']} 轮；选轮与报告成绩使用相同验证集。第 18、20 轮作为预先固定的对照。","",
        "| 模型 | 检测 mAP50（%） | 全部命中 | 极小框命中 | 重叠框命中 | 固定阈值误报 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for n in MODELS:
        m=models[n];lines.append(f"| {LABEL[n]} | {m['map50']:.4f} | {m['TP']}/{m['all_total']} | {m['tiny_hits']}/{m['tiny_total']} | {m['crowded_hits']}/{m['crowded_total']} | {m['FP']} |")
    lines+=["","AP50 使用原生筛选后所有分数大于 0.05 的候选，每类按分数排序，以全点插值积分。NMS IoU 为 0.60，每图最多 100 框。"
              "命中按分数至少 0.50、同类 IoU 至少 0.50 一对一匹配。极小框面积小于图像面积 1%；重叠框至少半数面积与另一真值框相交。","",
              "## 相比旧教师，同一个真值实例发生了什么变化","",
              "| 新教师 | 全部找回／丢失 | 极小框找回／丢失 | 重叠框找回／丢失 |","| --- | ---: | ---: | ---: |"]
    for n in NEW:
        p=result["paired"][n+"_vs_old_teacher"];lines.append("| "+" | ".join([LABEL[n],*[f"{p[g]['gained']}／{p[g]['lost']}" for g in ("all","tiny","crowded")]])+" |")
    lines+=["","## 新教师按类 AP50（%）","",
            "| 类别 | 旧教师第 18 轮 | 新教师第 18 轮 | 新教师第 20 轮 | 新教师验证选轮 |","| --- | ---: | ---: | ---: | ---: |"]
    for c in models["old_teacher"]["per_class"]:
        lines.append("| "+" | ".join([c,*[f"{models[n]['per_class'][c]['ap50']:.3f}" for n in ("old_teacher",*NEW)]])+" |")
    lines+=["","每类命中、误报、漏报和子集分母在 eval_full.json。eval_full_instances.csv 按图像 ID 和 XML 顺序列出全部真值框，含每个模型的匹配结果和得分。"
            "旧教师和 A0 复用已核验的逐图输出，新的判定遵循同一协议。各训练轮次来自同一条轨迹。不同训练样本数也改变了每轮优化步数。"]
    (root/"全量训练检测评估.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def evaluate(root,oldroot):
    sys.path.insert(0,os.environ["WSP_BASE_CODE"])
    import run_wsp as w
    from pilot_data import digest_ids
    from voc_heads import VOC_CLASSES
    torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    require(torch.cuda.is_available(),"CUDA required for the matched FP32 comparison")
    split_path=root/"split.json";split=read(split_path);splithash=sha(split_path)
    train,ids=w.split_ids(w.DATA,42,.8)
    official=(next(w.PROJECT.glob("*Cloud Studio*"))/"val_ids.txt").read_text(encoding="utf-8-sig").split()
    require(splithash==SPLIT_SHA and train==split["train"] and ids==split["validation"]==official and
            len(set(train))==len(train)==1258 and len(set(ids))==len(ids)==315 and not set(train)&set(ids),"Invalid split/overlap")
    oldpath=oldroot/"compare_val315.jsonl.gz";summary_path=oldroot/"compare_val315.json"
    require(sha(summary_path)==OLD_JSON_SHA and sha(oldpath)==OLD_LEDGER_SHA,"Previous teacher ledger or summary differs")
    old=read(summary_path)
    require(old["sha256"]["teacher_checkpoint"]==TEACHER_SHA and old["sha256"]["ledger"]==OLD_LEDGER_SHA and old["ids_sha256"]==digest_ids(ids),"Wrong archived reference")
    with gzip.open(oldpath,"rt",encoding="utf8") as f:
        ledger=[]
        for ln in f:
            r=json.loads(ln)
            ledger.append({**{k:r[k] for k in ("id","size","gt","teacher_gt","points_512")},
                           "predictions":{"old_teacher":r["teacher_native"],"A0_native":r["A0_native"],"A0_joint":r["A0_joint"]}})
    require([r["id"] for r in ledger]==ids,"Old evidence IDs differ")
    history=read(root/"history.json");trainreport=read(root/"report.json")
    require([r["epoch"] for r in history]==list(range(1,21)),"Incomplete training history")
    best=max((r for r in history if "dev" in r),key=lambda r:(r["dev"]["map50"],r["dev"]["tiny_hits"],-r["epoch"]))["epoch"]
    refs=trainreport["checkpoints"]
    require(trainreport["best_epoch"]==refs["best"]["epoch"]==best and refs["epoch18"]["epoch"]==18 and refs["epoch20"]["epoch"]==20,"Checkpoint selection mismatch")
    aliases={"best":f"epoch{best}"} if best in (18,20) else {}
    ds=lambda size:w.VOCMultiTask(w.DATA,ids,False,canvas=size,with_original=True)
    require(sha(w.SOURCE)==RAW_SHA,"Wrong raw epoch 21 checkpoint")
    cp=w.load_checkpoint(w.SOURCE)
    # The original multi-task trainer stores a zero-based epoch index.
    require(cp["epoch"]==20 and cp["args"]["canvas"]==512 and cp["args"]["score_threshold"]==.05 and cp["args"]["nms_iou"]==.6,"Raw epoch 21 inference protocol mismatch")
    raw=w.checked_model(cp["model"]);del cp
    forward(raw,ds(512),ledger,"raw_epoch21",False,8)
    del raw;gc.collect();torch.cuda.empty_cache()
    data=ds(640);model=Teacher(pretrained=None).cuda().float().eval().requires_grad_(False)
    for n in NEW:
        cp=checkpoint(root,n,refs[n],aliases,train,ids,splithash,history,digest_ids)
        if n not in aliases:
            model.load_state_dict(cp["model"],strict=True);del cp
            forward(model,data,ledger,n,True,4)
            print("FORWARDED",n,flush=True)
        else:del cp
    del model
    scores={};matches={};classes=list(VOC_CLASSES)
    for n in MODELS:
        if n in aliases:
            scores[n],matches[n]=scores[aliases[n]],matches[aliases[n]]
        else:scores[n],matches[n]=metrics(w,ledger,n,n,classes)
        refmodel={"old_teacher":"teacher_native","A0_native":"A0_native","A0_joint":"A0_joint"}.get(n)
        if refmodel:
            require(scores[n]==old["models"][refmodel],f"{n} does not reproduce archived per-class results")
        if n in NEW:
            h=history[refs[n]["epoch"]-1]["dev"]
            require(abs(scores[n]["map50"]-h["map50"])<.001 and scores[n]["tiny_hits"]==h["tiny_hits"] and
                    scores[n]["tiny_total"]==h["tiny_total"],f"{n} differs from training evaluation on the same IDs")
    p,events=paired(ledger,matches,aliases,classes)
    require(len(events)==676 and all(v["tiny_total"]==53 and v["crowded_total"]==164 for v in scores.values()),"Instance denominators mismatch")
    outfile=root/"eval_full.jsonl.gz";tmp=outfile.with_suffix(".partial")
    with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=3) as f:
        for r in ledger:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(outfile)
    csvpath=root/"eval_full_instances.csv";tmp=csvpath.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(events[0]));writer.writeheader();writer.writerows(events)
    tmp.replace(csvpath)
    result={"images":len(ids),"gt_instances":len(events),"train_images":len(train),"best_epoch":best,"aliases":aliases,
            "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),"precision":"FP32","original_view":True,
            "ids_sha256":digest_ids(ids),"train_ids_sha256":digest_ids(train),"checkpoints":refs,
            "forwards":{n:(315 if n=="raw_epoch21" or n in NEW and n not in aliases else 0) for n in MODELS},
            "hashes":{"ledger":sha(outfile),"instances_csv":sha(csvpath),"old_ledger":OLD_LEDGER_SHA,"old_summary":OLD_JSON_SHA,
                      "training_report":sha(root/"report.json"),"history":sha(root/"history.json"),"split":splithash,
                      "pretrained":PRETRAINED_SHA,"raw_epoch21_checkpoint":RAW_SHA},"models":scores,"paired":p}
    w.save_json(root/"eval_full.json",result);write_report(root,result)
    print("FULL_REPLAY_COMPLETE",[(n,slots["map50"]) for n,slots in scores.items()],flush=True)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True,help="Directory written by full training")
    cli.add_argument("--old-root",type=Path,required=True,help="Previous pilot run directory containing compare_val315.jsonl.gz")
    args=cli.parse_args();evaluate(args.root,args.old_root)
