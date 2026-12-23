"""Verify terminal teacher-pilot artifacts without loading a model or doing inference."""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

FIELDS=("macro_f1","map50","miou","mean")
REF=dict(zip(FIELDS,(92.62928956616857,80.32482608061548,83.49563280734003,85.48324948470803)))
A0_SHA="c5f25c3175b0d5e323ee7d564cd6fac5300ffb5f651dbd4004557fa1e8e857a0"
CLASS="飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 显示器".split()
TERMINAL={"complete":"学生配对评估完成","teacher_gate_not_met":"教师未通过准入门槛",
          "budget_insufficient":"预算不足，按协议停止","error":"试验因错误停止"}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dump_csv(path,columns,rows):
    tmp=path.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=columns)
        out.writeheader();out.writerows(rows)
    tmp.replace(path)


def ledger_metrics(rows,course):
    y=np.array([r["y"] for r in rows]); cls=np.array([r["cls"] for r in rows])
    f1=100*course.macro_f1(cls,y)
    cm=np.zeros(441,dtype=np.int64)
    for r in rows:
        idx,n=r["cm"];cm[idx]+=n
    cm=cm.reshape(21,21)
    diag=cm.diagonal();union=cm.sum(0)+cm.sum(1)-diag
    miou=100*float(np.mean(diag[union>0]/union[union>0]))
    def unpack(d):
        return {k:np.asarray(v) for k,v in d.items()}
    ap=100*course.detection_map([unpack(r["pred"]) for r in rows],[unpack(r["gt"]) for r in rows])[0]
    return dict(zip(FIELDS,(f1,ap,miou,(f1+ap+miou)/3)))


def false_positive_pairs(before,after,old_ids,new_ids):
    """Audit FP persistence using same class and IoU >= .5, greedy by new confidence."""
    from evidence import _iou
    available=set(old_ids); matched=[]; added=[]
    overlap=_iou(after["boxes"],before["boxes"])
    for j in sorted(new_ids,key=lambda k:(-after["scores"][k],k)):
        candidates=sorted(k for k in available if before["labels"][k]==after["labels"][j])
        if candidates:
            k=max(candidates,key=lambda k:overlap[j,k])
            if overlap[j,k]>=.5:
                available.remove(k); matched.append((k,j));continue
        added.append(j)
    return matched,added,sorted(available)


def paired(rows,out):
    from evidence import match_instances
    names=list(rows); comparisons=[(a,b) for k,b in enumerate(names) for a in names[:k]]
    cols=["子集","图像ID","GT索引","VOC类别","类别名","真值框","框面积占比","最大被覆盖比例",*names]
    cols.extend(f"{b}-{a}" for a,b in comparisons)
    instances=[];fps=[];totals={n:0 for n in names}
    pairs={f"{b}_vs_{a}":{"fp_added":0,"fp_removed":0,"fp_retained":0,
                           "tiny":{"gain":0,"loss":0},"crowded":{"gain":0,"loss":0}} for a,b in comparisons}
    group_counts={"tiny":0,"crowded":0}
    first=rows[names[0]]
    for ix,r in enumerate(first):
        truth=r["gt"];boxes=np.array(truth["boxes"]).reshape(-1,4)
        a=(boxes[:,2:]-boxes[:,:2]).prod(1); imagearea=np.prod(r["size"])
        overlap=np.maximum(0,np.minimum(boxes[:,None,2:],boxes[None,:,2:])-np.maximum(boxes[:,None,:2],boxes[None,:,:2])).prod(2)
        np.fill_diagonal(overlap,0)
        preds={n:rows[n][ix]["pred"] for n in names}
        hits={n:match_instances(p,truth) for n,p in preds.items()}
        fpids={}
        for n,p in preds.items():
            require(rows[n][ix]["id"]==r["id"] and rows[n][ix]["gt"]==truth,"Unpaired GT or image ID")
            fpids[n]=set(np.flatnonzero(np.asarray(p["scores"])>=.5).tolist())-set(hits[n].values())
            totals[n]+=len(fpids[n])
        for j,c in enumerate(truth["labels"]):
            cover=overlap[j].max()/max(1.,a[j])
            for group,keep in (("tiny",a[j]/imagearea<.01),("crowded",cover>=.5)):
                if not keep:
                    continue
                group_counts[group]+=1
                x=dict(zip(cols[:8],[group,r["id"],j,c,CLASS[c-1],json.dumps(truth["boxes"][j]),a[j]/imagearea,cover]))
                for n in names:
                    x[n]="命中" if j in hits[n] else "漏检"
                for n,m in comparisons:
                    old,new=j in hits[n],j in hits[m]
                    kind={(True,True):"持续命中",(False,False):"持续漏检",(False,True):"找回",(True,False):"丢失"}[old,new]
                    x[f"{m}-{n}"]=kind
                    if old!=new:
                        pairs[f"{m}_vs_{n}"][group]["gain" if new else "loss"]+=1
                instances.append(x)
        for n,m in comparisons:
            data=pairs[f"{m}_vs_{n}"];prev,nxt=preds[n],preds[m]
            kept,add,removed=false_positive_pairs(prev,nxt,fpids[n],fpids[m])
            data["fp_retained"]+=len(kept);data["fp_added"]+=len(add);data["fp_removed"]+=len(removed)
            for label,k,j in ([("新增",None,j) for j in add]+[("消除",k,None) for k in removed]+
                              [("持续",k,j) for k,j in kept]):
                cls=prev["labels"][k] if k is not None else nxt["labels"][j]
                fps.append({"对照":n,"新版本":m,"图像ID":r["id"],"状态":label,"类别":CLASS[cls-1],
                            "旧预测索引":k,"新预测索引":j,"旧置信度":prev["scores"][k] if k is not None else None,
                            "新置信度":nxt["scores"][j] if j is not None else None,
                            "旧框":json.dumps(prev["boxes"][k]) if k is not None else "",
                            "新框":json.dumps(nxt["boxes"][j]) if j is not None else ""})
    require(group_counts=={"tiny":53,"crowded":164},f"Unexpected group counts {group_counts}")
    dump_csv(out/"极小与重叠框逐实例.csv",cols,instances)
    if comparisons:
        fp_cols=["对照","新版本","图像ID","状态","类别","旧预测索引","新预测索引","旧置信度","新置信度","旧框","新框"]
        dump_csv(out/"检测误报逐框配对.csv",fp_cols,fps)
    for n,m in comparisons:
        p=pairs[f"{m}_vs_{n}"]
        require(p["fp_retained"]+p["fp_removed"]==totals[n] and p["fp_retained"]+p["fp_added"]==totals[m],"FP counts disagree")
    return {"instance_rows":group_counts,"false_positives":totals,"pairs":pairs}


def audit(root,out,metric_code=None):
    state=read(root/"state.json");status=state["status"]
    require(status in TERMINAL,f"Not a terminal state: {status}")
    out.mkdir(parents=True,exist_ok=True)
    elapsed=state["updated_unix"]-state["start_unix"];budget=state["budget_seconds"]
    require(elapsed>=0 and 0<budget<=21600,"Invalid experiment timing")
    if "baseline_sha256" in state:
        require(state["baseline_sha256"]==A0_SHA,"A0 checkpoint hash mismatch")
    data={"status":status,"elapsed_seconds":elapsed,"budget_seconds":budget,"within_cap":elapsed<=budget,
          "verified_ledgers":{},"working_summaries":{}}
    brief=root/"pilot_brief.zip"
    if brief.is_file():
        with ZipFile(brief) as z:
            require(z.testzip() is None,"Damaged pilot brief member")
            for entry in z.namelist():
                relative=Path(entry)
                require(not relative.is_absolute() and ".." not in relative.parts,"Unsafe brief member")
                require((root/relative).read_bytes()==z.read(entry),f"Extracted member differs from brief: {entry}")
            data["brief"]={"sha256":sha(brief),"members_verified":len(z.namelist())}
    split=read(root/"split.json") if (root/"split.json").exists() else None
    if split:
        t=set(split["train"]);v=set(split["validation"]);tr=set(split["teacher_train"]);dev=set(split["teacher_dev"])
        require([len(t),len(v),len(tr),len(dev)]==[1258,315,1058,200] and not t&v and not tr&dev and tr|dev==t,"Split mismatch")
        val_digest=hashlib.sha256(("\n".join(split["validation"])+"\n").encode()).hexdigest()
        require(state.get("validation_id_sha256",val_digest)==val_digest,"Validation ID SHA mismatch")
        data["validation_id_sha256"]=val_digest
    summaries={};available={}
    for arm in ("A0","A1","A2"):
        sp=root/(arm+".json");lp=root/(arm+".jsonl.gz")
        if not sp.exists():
            require(not lp.exists(),f"{arm} ledger has no matching summary")
            continue
        saved=read(sp);m=saved["metrics"];summaries[arm]=m
        require(m["n"]==315 and abs(np.mean([m[k] for k in FIELDS[:3]])-m["mean"])<1e-8,"Invalid full validation summary")
        if arm=="A0":
            require(all(abs(m[k]-REF[k])<=.001 for k in REF) and m["targets"]["tiny_detect"]==[12,53] and
                    m["targets"]["crowd_detect"]==[79,164],"A0 failed to reproduce the historical-head winner")
            if "A0" in state:
                require(state["A0"]==m,"State records a different A0 result")
        if lp.exists():
            require(sha(lp)==saved["ledger_sha256"],f"{arm} ledger hash mismatch")
            records=read_rows(lp);available[arm]=records
            require(split and [r["id"] for r in records]==split["validation"],f"{arm} ledger IDs mismatch")
            data["verified_ledgers"][arm]={"sha256":saved["ledger_sha256"]}
            if metric_code and metric_code.exists():
                spec=importlib.util.spec_from_file_location("course_metrics",metric_code)
                course=importlib.util.module_from_spec(spec);spec.loader.exec_module(course)
                rec=ledger_metrics(records,course)
                require(all(abs(rec[k]-m[k])<1e-8 for k in REF),f"{arm} rescoring mismatch")
                data["verified_ledgers"][arm]["recomputed"]=rec
    if status in ("complete","teacher_gate_not_met"):
        require("A0" in summaries and split is not None,"Missing A0 or verified split")
    hist=read(root/"teacher/history.json") if (root/"teacher/history.json").exists() else []
    tc=read(root/"teacher_config.json") if (root/"teacher_config.json").exists() else {}
    require([r["epoch"] for r in hist]==list(range(1,len(hist)+1)),"Teacher history discontinuity")
    if status in ("complete","teacher_gate_not_met"):
        require(tc and len(hist)==tc["epochs"],"Teacher did not finish its configured epochs")
    valid=[r for r in hist if "dev" in r]
    best=max(valid,key=lambda r:(r["dev"]["tiny_hits"],r["dev"]["map50"])) if valid else None
    data["teacher"]={"planned_epochs":tc.get("epochs"),"recorded_epochs":len(hist),"best_epoch":best["epoch"] if best else None,
                     "train_seconds":sum(r["train"]["seconds"] for r in hist),"dev_seconds":sum(r["dev"]["seconds"] for r in valid),
                     "best_dev":best["dev"] if best else None}
    gate=read(root/"teacher_gate.json") if (root/"teacher_gate.json").exists() else None
    if gate:
        g,l=gate["gained"],gate["lost"]
        require(all(len({(v["id"],v["gt_index"]) for v in group})==len(group) for group in (g,l)),"Repeated gate evidence")
        gkeys={(v["id"],v["gt_index"]) for v in g};lkeys={(v["id"],v["gt_index"]) for v in l}
        require(not gkeys&lkeys and all(v["id"] in set(split["teacher_dev"]) for v in g+l),"Gate manifest mismatch")
        support=sum(v["points_512"]>0 for v in g)
        passed=len(g)>=2 and len(g)>len(l) and support>=1
        require(len(g)==gate["gain_count"] and len(l)==gate["loss_count"] and support==gate["gained_with_points_512"]
                and gate["teacher_hits"]-gate["a0_hits"]==len(g)-len(l) and bool(gate["passed"])==passed,"Gate arithmetic mismatch")
        require(gate["images"]==200 and gate["view"]=="original" and gate["score_min"]==gate["iou_min"]==.5,"Gate protocol mismatch")
        if "teacher_gate" in state:require(gate==state["teacher_gate"],"Gate and terminal state differ")
        if best:
            require(best["dev"]["tiny_hits"]==gate["teacher_hits"] and best["dev"]["tiny_total"]==gate["tiny_total"],
                    "Selected teacher history and gate operating point differ")
        if (root/"teacher_dev.jsonl.gz").exists() and (root/"A0_teacher_dev.jsonl.gz").exists():
            from evidence import teacher_gate
            raw_a=read_rows(root/"A0_teacher_dev.jsonl.gz")
            raw_t=read_rows(root/"teacher_dev.jsonl.gz")
            require(teacher_gate({r["id"]:r for r in raw_t},raw_a,split["teacher_dev"])==gate,"Gate ledger replay failed")
            data["gate_raw_replay"]=True
        if (root/"A0_teacher_dev.json").exists():
            require(read(root/"A0_teacher_dev.json")["metrics"]["targets"]["tiny_detect"]==[gate["a0_hits"],gate["tiny_total"]],"A0 teacher-dev hits mismatch")
        if status=="teacher_gate_not_met":require(not passed and set(summaries)=={"A0"},"Inconsistent failed gate")
    if status=="complete":
        require(gate and gate["passed"] and set(summaries)=={"A0","A1","A2"},"Invalid completed experiment")
        st=state["student_runs"];require(st["A1"]["optimizer_steps"]==st["A2"]["optimizer_steps"] and st["A1"]["completed_epochs"]==st["A2"]["completed_epochs"],"Student schedules differ")
    if status=="teacher_gate_not_met":require(gate is not None,"Missing teacher gate")
    data.update(gate=gate,working_summaries=summaries)
    if "A0" in available:
        data["instance_audit"]=paired(available,out)
    if (root/"comparison.json").exists():
        comp=read(root/"comparison.json")
        require(comp["metrics"]==summaries and comp["n"]==315,"Comparison archive mismatch")
        if "instance_audit" in data:
            for tag,p in data["instance_audit"]["pairs"].items():
                for group in ("tiny","crowded"):
                    rec=comp["paired"][tag]["instances"][group]
                    require((rec["gain_count"],rec["loss_count"])==(p[group]["gain"],p[group]["loss"]),"Paired instance mismatch")
        data["archive_pair_counts"]={tag:{x:[p["instances"][x]["gain_count"],p["instances"][x]["loss_count"]]
                                       for x in ("all","tiny","crowded")} for tag,p in comp["paired"].items()}
    lines=["# 检测教师蒸馏试验复核","",f"**终态为{TERMINAL[status]}。** 从首次启动到终态记录经过 {elapsed/60:.1f} 分钟，"
           f"本次上限为 {budget/60:.0f} 分钟，"+("在预算内完成。" if elapsed<=budget else f"超过预算 {(elapsed-budget)/60:.1f} 分钟。")]
    if status in ("error","budget_insufficient"):
        lines+=["",f"记录的停止阶段为 {state.get('stage',state.get('failed_stage','未记录'))}。"+str(state.get("error",state.get("reason","")))]
    if tc or hist:
        n=data["teacher"];lines+=["","## 教师训练","",f"目标 {tc.get('epochs','未记录')} 轮，归档 {len(hist)} 轮。训练循环累计 {n['train_seconds']/60:.1f} 分钟，"
                f"开发组评估累计 {n['dev_seconds']/60:.1f} 分钟。这两项来自逐轮计时，整体耗时另含数据、检查点写入等环节。"]
    if best:
        v=best["dev"]
        lines+=["",f"按开发组极小框命中数优先、mAP50 次优先选择第 {best['epoch']} 轮；该轮极小框命中 {v['tiny_hits']}/{v['tiny_total']}，检测 mAP50 为 {v['map50']:.4f}%。"]
    if gate:
        lines+=["","## 200 张教师开发图的准入判断","",
                f"原视图上，A0 与教师分别命中 {gate['a0_hits']}/{gate['tiny_total']} 和 {gate['teacher_hits']}/{gate['tiny_total']} 个极小框。"
                f"教师找回 {len(gate['gained'])} 个，同时丢失 {len(gate['lost'])} 个。找回的框中 {gate['gained_with_points_512']} 个在 512 输入下有可分配的 FCOS 正样本点。",
                "预设条件要求至少找回 2 个、找回多于丢失，且至少一个找回的框可供学生分配正样本点。"]
        if status=="teacher_gate_not_met":
            lines+=["","教师未达到准入条件，流程在训练学生前结束。315 张课程验证图上只测得 A0，无法估计蒸馏对学生的增益。"]
    if summaries:
        lines+=["","## 315 张课程验证图","",
                "| 版本 | 分类 Macro-F1 | 检测 mAP50 | 分割 mIoU | 综合 | 极小框命中 | 重叠框命中 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm,m in summaries.items():
            c=["/".join(map(str,m["targets"][k])) for k in ("tiny_detect","crowd_detect")]
            lines.append("| "+" | ".join([arm,*[f"{m[k]:.4f}" for k in FIELDS],*c])+" |")
        lines+=["","A0 为原骨干与任务头混合试验选定的历史头组合，参考综合分 85.48325。A1 为同训练步数的监督对照，A2 增加教师信号。"]
    if "A2" in summaries and "A1" in summaries:
        for ref in ("A1","A0"):
            lines+=["",f"A2 相对 {ref} 的综合分变化为 {summaries['A2']['mean']-summaries[ref]['mean']:+.4f}，检测 mAP50 变化为 {summaries['A2']['map50']-summaries[ref]['map50']:+.4f} 个百分点。"]
    if "instance_audit" in data:
        ins=data["instance_audit"]
        lines+=["","## 逐实例核对","","已按真值索引分别列出全部 53 个极小框和 164 个重叠框，同一实例可分别计入两组。"
                "置信度和同类 IoU 均取至少 0.50，每个真值框最多命中一次。","",
                "各模型固定阈值下的检测误报总数为 "+"、".join(f"{n} {v} 个" for n,v in ins["false_positives"].items())+"。"]
        if ins["pairs"]:
            lines+=["","对于尚未匹配真值的预测，按新版本置信度降序，取同一图中可用的旧版同类误报，IoU 至少 0.50 时记为持续误报，其余分别记为新增或消除。",
                    "","| 配对 | 极小框找回／丢失 | 重叠框找回／丢失 | 误报新增／消除 | 持续误报 |","| --- | ---: | ---: | ---: | ---: |"]
            for tag,r in ins["pairs"].items():
                lines.append(f"| {tag} | {r['tiny']['gain']}／{r['tiny']['loss']} | {r['crowded']['gain']}／{r['crowded']['loss']} | {r['fp_added']}／{r['fp_removed']} | {r['fp_retained']} |")
    elif summaries:
        lines+=["","本地摘要归档未含逐图预测账本。本报告核对汇总值、划分与准入算式；逐框 CSV 和误报变化需要原始预测账本。"]
        if "archive_pair_counts" in data:
            lines+=["","云端配对摘要中记录的找回／丢失如下，原始逐框证据尚待在本地复算。","",
                    "| 配对 | 全部 | 极小框 | 重叠框 |","| --- | ---: | ---: | ---: |"]
            for tag,p in data["archive_pair_counts"].items():
                lines.append("| "+" | ".join([tag,*["／".join(map(str,p[k])) for k in ("all","tiny","crowded")]])+" |")
    (out/"试验审计.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    (out/"检测教师蒸馏试验复核.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True,help="Directory holding state.json and teacher/history.json")
    cli.add_argument("--out",type=Path)
    default=Path(os.environ.get("VOC_PROJECT",Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))/"基线（不包括权重）/_train/metrics.py"
    cli.add_argument("--metric-code",type=Path,default=default)
    args=cli.parse_args()
    result=audit(args.root,args.out or args.root,args.metric_code)
    print(result["status"],"within_cap",result["within_cap"],"raw",list(result["verified_ledgers"]))
