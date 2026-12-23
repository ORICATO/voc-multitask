"""Paired, original-view evaluation of supervised and selectively distilled FCOS heads."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

PARENT=Path(os.environ.get("VOC_PILOT",Path(__file__).resolve().parents[1]))
if str(PARENT) not in sys.path:
    sys.path.append(str(PARENT))
if os.environ.get("WSP_BASE_CODE") and os.environ["WSP_BASE_CODE"] not in sys.path:
    sys.path.append(os.environ["WSP_BASE_CODE"])
from audit_pilot import false_positive_pairs
from evidence import match_instances
from compare_val315 import subset_flags

CLASSES="aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
IDS_SHA="19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
METRICS=("macro_f1","map50","miou","mean")
THRESHOLDS={"kd_tiny_min":14,"kd_minus_truth_tiny_min":2,"kd_minus_base_mean_min_pp":-.05,"new_fp_max":3}
REF={"raw_base":(92.6292895662,80.0100614243,83.0389815836,85.22611,78.8400,12,77),
     "A0_base":(92.6292895662,80.3248260806,83.4956328073,85.4832494847,79.1022074622,12,79)}
BASE_SHA={"raw_base":"0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f",
          "A0_base":"c5f25c3175b0d5e323ee7d564cd6fac5300ffb5f651dbd4004557fa1e8e857a0"}


def check(ok,message):
    if not ok: raise ValueError(message)


def file_sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def id_sha(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def json_write(p,data):
    tmp=p.with_suffix(p.suffix+".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(p)


def csv_write(p,fields,rows):
    tmp=p.with_suffix(p.suffix+".partial")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    tmp.replace(p)


def log(root,msg):
    with (root/"selective_score.log").open("a",encoding="utf-8") as f:f.write(msg+"\n")
    print(msg,flush=True)


def prediction(row,mode):
    return row["pred"] if mode=="joint" else {**row["pred"],"scores":row["native_scores"]}


def describe(w,rows):
    joint=w.summarize(rows)
    det={}
    array=lambda d:{k:np.asarray(v) for k,v in d.items()}
    gt=[array(r["gt"]) for r in rows]
    for mode in ("native","joint"):
        pp=[prediction(r,mode) for r in rows]
        ap,aps=w.detection_map([array(p) for p in pp],gt)
        total=tp=fp=tiny_hits=crowd_hits=0
        by={c:dict(ap50=float(aps[i])*100,TP=0,FP=0,FN=0) for i,c in enumerate(CLASSES)}
        for r,p in zip(rows,pp):
            hits=match_instances(p,r["gt"]);assigned=set(hits.values())
            tiny,crowd=subset_flags(r["gt"]["boxes"],r["size"])
            tiny_hits+=sum(bool(tiny[j]) for j in hits);crowd_hits+=sum(bool(crowd[j]) for j in hits)
            for j,c in enumerate(r["gt"]["labels"]):
                by[CLASSES[c-1]]["TP" if j in hits else "FN"]+=1
            for k,(s,c) in enumerate(zip(p["scores"],p["labels"])):
                if s>=.5 and k not in assigned:by[CLASSES[c-1]]["FP"]+=1;fp+=1
            total+=len(tiny);tp+=len(hits)
        det[mode]=dict(map50=float(ap)*100,TP=tp,FP=fp,FN=total-tp,tiny_hits=tiny_hits,crowded_hits=crowd_hits,per_class=by)
    check(total==676 and joint["targets"]["tiny_detect"]==[det["joint"]["tiny_hits"],53] and
          joint["targets"]["crowd_detect"]==[det["joint"]["crowded_hits"],164] and
          abs(joint["map50"]-det["joint"]["map50"])<1e-8,"Detection scorer and 315-image ledger disagree")
    return {"joint":joint,"detection":det}


def verify_base(name,measured):
    if name not in REF:return
    expected=REF[name];j=measured["joint"];native=measured["detection"]["native"]
    check(all(abs(j[k]-v)<.001 for k,v in zip(METRICS,expected[:4])),f"{name} joint metrics failed fixed reference: {j}")
    check(j["targets"]["tiny_detect"]==[expected[5],53] and j["targets"]["crowd_detect"]==[expected[6],164],f"{name} target hits mismatch")
    # Raw reference was archived with batch eight and a different cuDNN benchmark setting.
    tol=.06 if name=="raw_base" else .001
    check(abs(native["map50"]-expected[4])<=tol,f"{name} native AP differs by > {tol} percentage points")


@torch.inference_mode()
def score_one(model,ds,cfg,ids,name,root,*,checkpoint_sha256=None):
    """Run each image through the model once; native and joint decisions share these exact outputs."""
    import run_wsp as w
    root=Path(root);d=root/"score";d.mkdir(parents=True,exist_ok=True)
    check(bool(name) and Path(name).name==name,"Invalid arm name")
    ids=list(ids);lookup={iid:i for i,iid in enumerate(ds.ids)}
    check(len(ids)==len(set(ids))==315 and id_sha(ids)==IDS_SHA and set(ids)<=lookup.keys(),"Unexpected validation IDs or order")
    check(not model.training and not ds.train and ds.canvas==512 and all(p.dtype==torch.float32 for p in model.parameters()),
          "Expected FP32 eval-mode student and unaugmented 512 inputs")
    check([cfg[k] for k in ("class_threshold","score_threshold","nms_iou")]==[.5,.05,.6],"Unexpected inference configuration")
    if name in BASE_SHA and checkpoint_sha256 is not None:check(checkpoint_sha256==BASE_SHA[name],f"{name}: wrong weight SHA")
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    rows=[];device=next(model.parameters()).device
    log(root,"SCORE_START "+name)
    with torch.autocast(device_type=device.type,enabled=False):
        for start in range(0,len(ids),6):
            samples=[ds[lookup[i]] for i in ids[start:start+6]]
            geo=[s["geometry"] for s in samples]
            x=torch.stack([s["image"] for s in samples]).to(device=device,dtype=torch.float32)
            outputs=model(x,geo)
            native=model.heads.predict(outputs,geo,class_threshold=.5,score_threshold=.05,nms_iou=.6)
            for i,(p,s,g) in enumerate(zip(native,samples,geo)):
                q=w.apply_selected(p,outputs["segmentation"][i],g,w.RULE)
                check(torch.equal(p["boxes"],q["boxes"]) and torch.equal(p["labels"],q["labels"]),"Expected shared native/joint box geometry")
                rows.append(dict(w.row_record(s,q),size=list(s["original_size"]),native_scores=p["scores"].cpu().tolist()))
    check([r["id"] for r in rows]==ids,"Evaluation order changed")
    measured=describe(w,rows);verify_base(name,measured)
    ledger=d/(name+".jsonl.gz");tmp=ledger.with_suffix(".partial")
    with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=3) as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(ledger)
    measured.update(name=name,images=len(rows),image_forwards=len(rows),batch=6,precision="FP32",view="original",
                    ids_sha256=IDS_SHA,checkpoint_sha256=checkpoint_sha256,ledger_sha256=file_sha(ledger))
    json_write(d/(name+".json"),measured)
    log(root,f"SCORE_DONE {name} mean={measured['joint']['mean']:.6f} native_AP={measured['detection']['native']['map50']:.6f}")
    return measured


def pairs_for(arms):
    pairs=[]
    for group in arms.values():
        pairs.append((group["truth"],group["base"]))
        if group.get("kd"):
            pairs.extend([(group["kd"],group["truth"]),(group["kd"],group["base"])])
    return pairs


def signed_groups():
    return {g:{"gained":[],"lost":[]} for g in ("all","tiny","crowded")}


def paired_artifacts(root,data,pairs):
    names=list(data);updates={};events=[];fp_rows=[]
    for a,b in pairs:
        updates[f"{a}_vs_{b}"]={mode:{"instances":signed_groups(),"FP":{"added":0,"removed":0,"retained":0},
              "by_class":{c:dict(gained=0,lost=0,fp_added=0,fp_removed=0) for c in CLASSES}} for mode in ("native","joint")}
    for ix,r in enumerate(data[names[0]]):
        gt=r["gt"];tiny,crowd=subset_flags(gt["boxes"],r["size"])
        hit={};fps={};pred={}
        for n in names:
            row=data[n][ix]
            check(row["id"]==r["id"] and row["gt"]==gt and row["y"]==r["y"] and row["size"]==r["size"],"Paired ground truth mismatch")
            for mode in ("native","joint"):
                p=pred[n,mode]=prediction(row,mode);h=hit[n,mode]=match_instances(p,gt)
                fps[n,mode]=set(np.flatnonzero(np.asarray(p["scores"])>=.5).tolist())-set(h.values())
        for j,c in enumerate(gt["labels"]):
            cls=CLASSES[c-1]
            event=dict(image_id=r["id"],gt_index=j,class_name=cls,gt_box=json.dumps(gt["boxes"][j]),tiny=int(tiny[j]),crowded=int(crowd[j]))
            for n in names:
                for mode in ("native","joint"):
                    k=hit[n,mode].get(j)
                    event[f"{n}_{mode}_hit"]=int(k is not None)
                    event[f"{n}_{mode}_score"]=pred[n,mode]["scores"][k] if k is not None else None
            for a,b in pairs:
                for mode in ("native","joint"):
                    new,old=j in hit[a,mode],j in hit[b,mode]
                    if new==old:continue
                    bucket=updates[f"{a}_vs_{b}"][mode];action="gained" if new else "lost"
                    bucket["by_class"][cls][action]+=1
                    for g,inside in (("all",True),("tiny",tiny[j]),("crowded",crowd[j])):
                        if inside:bucket["instances"][g][action].append([r["id"],j,cls])
            events.append(event)
        for a,b in pairs:
            for mode in ("native","joint"):
                before,after=pred[b,mode],pred[a,mode];u=updates[f"{a}_vs_{b}"][mode]
                kept,add,removed=false_positive_pairs(before,after,fps[b,mode],fps[a,mode])
                for kind,k,j in ([("added",None,j) for j in add]+[("removed",k,None) for k in removed]+[("retained",k,j) for k,j in kept]):
                    u["FP"][kind]+=1
                    cls=CLASSES[(after["labels"][j] if j is not None else before["labels"][k])-1]
                    if kind!="retained":u["by_class"][cls]["fp_"+kind]+=1
                    fp_rows.append(dict(after=a,before=b,mode=mode,image_id=r["id"],status=kind,class_name=cls,
                                        before_index=k,after_index=j,before_score=before["scores"][k] if k is not None else None,
                                        after_score=after["scores"][j] if j is not None else None,
                                        before_box=json.dumps(before["boxes"][k]) if k is not None else "",
                                        after_box=json.dumps(after["boxes"][j]) if j is not None else ""))
    check(len(events)==676 and sum(r["tiny"] for r in events)==53 and sum(r["crowded"] for r in events)==164,"Instance counts differ from fixed dataset")
    csv_write(root/"selective_instances.csv",list(events[0]),events)
    csv_write(root/"selective_fp.csv",["after","before","mode","image_id","status","class_name","before_index","after_index","before_score","after_score","before_box","after_box"],fp_rows)
    return updates


def deltas(a,b):
    return {k:a["joint"][k]-b["joint"][k] for k in METRICS}


def select_success(group,stats,paired,th):
    if not group.get("kd"):return {"status":"not_evaluated","reason":"No KD result supplied for this start"}
    k,t,b=(group[n] for n in ("kd","truth","base"))
    kd,truth,base=(stats[n] for n in (k,t,b))
    tx=paired[f"{k}_vs_{t}"]["joint"];f=tx["FP"]["added"];a=kd["detection"]["joint"]["tiny_hits"]
    d=a-truth["detection"]["joint"]["tiny_hits"]
    checks={"tiny_absolute":a>=th["kd_tiny_min"],"tiny_increment":d>=th["kd_minus_truth_tiny_min"],
            "map_improves":kd["joint"]["map50"]>truth["joint"]["map50"],"mean_improves":kd["joint"]["mean"]>truth["joint"]["mean"],
            "mean_retained":kd["joint"]["mean"]-base["joint"]["mean"]>=th["kd_minus_base_mean_min_pp"],"new_fp_budget":f<=th["new_fp_max"]}
    return {"status":"pass" if all(checks.values()) else "fail","checks":checks,"observed":{"tiny_hits":a,"tiny_delta":d,
            "kd_minus_truth":deltas(kd,truth),"kd_minus_base":deltas(kd,base),"unmatched_new_fp":f},
            "failed":[k for k,v in checks.items() if not v]}


def make_report(s):
    table=["# 选择性检测蒸馏的配对验证","",
        "每个版本对同一批 315 张验证原图做一次 512 输入的 FP32 前向。原生检测和联合推理评分使用同一批候选框。"
        "raw 为原始第 21 轮，A0 为骨干与历史任务头混合的已验证起点；truth 仅接受真值监督，kd 在相同起点上加入教师信号。","",
        "| 版本 | 原生检测 mAP50 | 联合分类 | 联合检测 | 联合分割 | 综合 | 极小框命中 | 重叠框命中 | 检测误报 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n,r in s["arms"].items():
        d=r["detection"]["joint"];m=r["joint"]
        table.append("| "+" | ".join([n,f"{r['detection']['native']['map50']:.4f}",*[f"{m[k]:.4f}" for k in METRICS],
                                  f"{d['tiny_hits']}/53",f"{d['crowded_hits']}/164",str(d["FP"])])+" |")
    table += ["","## 同起点的增益和损失","",
        "| 比较（前者减后者） | 推理 | mAP50 变化 | 全部找回／丢失 | 极小框找回／丢失 | 重叠框找回／丢失 | 误报新增／消除 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for tag,rec in s["paired"].items():
        for mode in ("joint","native"):
            b=rec[mode];fp=b["FP"]
            hits=[f"{len(b['instances'][g]['gained'])}／{len(b['instances'][g]['lost'])}" for g in ("all","tiny","crowded")]
            table.append("| "+" | ".join([tag,"联合" if mode=="joint" else "原生",f"{b['map50_delta_pp']:+.4f}",*hits,f"{fp['added']}／{fp['removed']}"])+" |")
    table+=["","置信度与同类 IoU 均至少 0.50 时记为命中，每个真值最多匹配一个预测。极小框占图像面积不足 1%，重叠框至少半数面积与另一个真值框相交。"
             "旧、新版本的误报在同图同类且 IoU 至少 0.50 时按置信度一对一配对，新增误报单独计数。","","## 预设成功条件","",
             "以联合推理为主。KD 需命中至少 14 个极小框，且比同起点的 truth 多至少 2 个；联合检测 mAP50 和综合分都要高于 truth。"
             "相对同起点基线，综合分可下降至多 0.05 个百分点；相对 truth，逐框对齐后新增误报至多 3 个。"]
    reasons={"tiny_absolute":"极小框总命中","tiny_increment":"比真值训练多命中的极小框数","map_improves":"检测分提升",
             "mean_improves":"综合分提升","mean_retained":"相对基线的综合分","new_fp_budget":"新增误报限额"}
    for start,rec in s["success"].items():
        if rec["status"]=="not_evaluated":table+=["",f"**{start} 起点**未提交 KD 评测结果。"];continue
        o=rec["observed"];bad="、".join(reasons[k] for k in rec["failed"])
        table+=["",f"**{start} 起点**"+("通过全部条件。" if not bad else f"未通过；未达到的条件为{bad}。")+
                f"KD 极小框命中 {o['tiny_hits']}/53，比 truth 净增 {o['tiny_delta']:+d}；新增误报 {o['unmatched_new_fp']} 个。"
                f"与 truth 相比，联合 mAP50 和综合分分别变化 {o['kd_minus_truth']['map50']:+.4f} 和 {o['kd_minus_truth']['mean']:+.4f} 个百分点。"]
        arm=s["groups"][start];comparison=s["paired"][arm["kd"]+"_vs_"+arm["truth"]]["joint"]
        for side,what in (("gained","找回"),("lost","丢失")):
            boxes=comparison["instances"]["tiny"][side]
            if boxes:
                table.append(f"极小框{what}的实例为 "+"、".join(f"{i}（{c}，框 {j}）" for i,j,c in boxes)+"。")
    if s["cross_start"]:
        d=s["cross_start"]
        table+=["","两种起点分别计算 KD 减 truth，再以 A0 的变化减 raw 的变化。"
                f"联合检测 mAP50 的配对差分为 {d['joint']['map50']:+.4f}，综合分为 {d['joint']['mean']:+.4f} 个百分点；"
                f"极小框净命中的差分为 {d['tiny_hits_delta']:+d} 个，原生检测 mAP50 的配对差分为 {d['native_map50_pp']:+.4f} 个百分点。"
                "这些差分描述这批验证图上的结果。"]
    table+=["","selective_instances.csv 列出全部 676 个真实框及每个模型、每种推理模式的命中状态和置信度。"
            "selective_fp.csv 列出每个误报的配对。selective_summary.json 保留每类 AP、逐类贡献及所有改变的图像 ID 和真值框索引。"]
    return "\n".join(table)+"\n"


def finish_scores(root,arms,thresholds=None):
    root=Path(root);th=dict(THRESHOLDS)
    if thresholds is not None:check(thresholds==th,"Supplied criteria differ from the frozen comparison")
    check(set(arms)=={"raw","A0"} and all(a.get("base")==start+"_base" and a.get("truth")==start+"_truth"
          and a.get("kd") in (None,start+"_kd") for start,a in arms.items()),"Unexpected paired arm names")
    names=[g[k] for start in ("raw","A0") for g in [arms[start]] for k in ("base","truth","kd") if g.get(k)]
    data={};stats={}
    for n in names:
        folder=root/"score";p=folder/(n+".jsonl.gz");s=json.loads((folder/(n+".json")).read_bytes())
        check(s["name"]==n and s["images"]==s["image_forwards"]==315 and s["ids_sha256"]==IDS_SHA and file_sha(p)==s["ledger_sha256"],"Ledger manifest mismatch "+n)
        with gzip.open(p,"rt",encoding="utf-8") as f:data[n]=[json.loads(line) for line in f]
        check(len(data[n])==315 and id_sha([r["id"] for r in data[n]])==IDS_SHA,"Ledger IDs changed")
        verify_base(n,s);stats[n]=s
    pairs=pairs_for(arms);out=paired_artifacts(root,data,pairs)
    for a,b in pairs:
        rec=out[f"{a}_vs_{b}"];rec["joint_delta_pp"]=deltas(stats[a],stats[b])
        for mode in ("native","joint"):
            g=rec[mode];da=stats[a]["detection"][mode];db=stats[b]["detection"][mode]
            g["map50_delta_pp"]=da["map50"]-db["map50"]
            check(g["FP"]["added"]+g["FP"]["retained"]==da["FP"] and g["FP"]["removed"]+g["FP"]["retained"]==db["FP"],"FP pairing totals failed")
            for grp,k in (("all","TP"),("tiny","tiny_hits"),("crowded","crowded_hits")):
                check(len(g["instances"][grp]["gained"])-len(g["instances"][grp]["lost"])==da[k]-db[k],"GT pair totals failed")
            for cls,counts in g["by_class"].items():counts["ap50_delta_pp"]=da["per_class"][cls]["ap50"]-db["per_class"][cls]["ap50"]
    success={start:select_success(g,stats,out,th) for start,g in arms.items()};interaction=None
    if all(g.get("kd") for g in arms.values()):
        raw=out["raw_kd_vs_raw_truth"];tuned=out["A0_kd_vs_A0_truth"]
        interaction={"direction":"(A0_kd - A0_truth) - (raw_kd - raw_truth)",
            "joint":{k:tuned["joint_delta_pp"][k]-raw["joint_delta_pp"][k] for k in METRICS},
            "native_map50_pp":tuned["native"]["map50_delta_pp"]-raw["native"]["map50_delta_pp"],
            "tiny_hits_delta":success["A0"]["observed"]["tiny_delta"]-success["raw"]["observed"]["tiny_delta"]}
    s=dict(groups=arms,images=315,instances=676,tiny=53,crowded=164,thresholds=th,arms=stats,
           paired=out,success=success,cross_start=interaction,instances_sha256=file_sha(root/"selective_instances.csv"),fp_sha256=file_sha(root/"selective_fp.csv"))
    json_write(root/"selective_summary.json",s)
    (root/"选择性蒸馏配对评测.md").write_text(make_report(s),encoding="utf-8")
    log(root,"SELECTIVE_SCORING_COMPLETE "+str({k:v["status"] for k,v in success.items()}))
    return s
