"""Recompute VOC metrics on a previously archived 157/158 split, from compact ledgers only."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from report_mix import BACK, HEAD, LOCAL, KEYS, table, write

HERE = Path(__file__).resolve().parent
SPLIT_SHA = "59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a"
SPLIT_LOCAL = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业/原图盆栽识别_权重编辑与检测辅助/results/split.json"
DET = {"none":"00", "cls":"00", "det":"10", "seg":"01", "cls_det":"10",
       "cls_seg":"01", "det_seg":"11", "all_heads":"11", "historical":"00"}


def split_ids(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA:
        raise ValueError("This file differs from the archived two-way split")
    data = json.loads(raw)
    ids = {k: data[k] for k in ("dev","hold")}
    if [len(set(ids[k])) for k in ids] != [157,158] or set(ids["dev"]) & set(ids["hold"]):
        raise ValueError("Unexpected overlap or split counts")
    return ids


def static_matches(pred, truth):
    """Best same-class GT for every box, preserving the original target order at IoU ties."""
    b = np.asarray(pred["boxes"], dtype=float).reshape(-1,4)
    c = np.asarray(pred["labels"], dtype=int)
    g = np.asarray(truth["boxes"], dtype=float).reshape(-1,4)
    lab = np.asarray(truth["labels"], dtype=int)
    if not len(b) or not len(g):
        return c, np.full(len(b), -1, dtype=int)
    inter = np.clip(np.minimum(b[:,None,2:],g[None,:,2:]) -
                    np.maximum(b[:,None,:2],g[None,:,:2]), 0, None).prod(2)
    union = (b[:,2:]-b[:,:2]).prod(1)[:,None] + (g[:,2:]-g[:,:2]).prod(1)[None,:] - inter
    iou = np.where(c[:, None] == lab[None, :], inter / np.maximum(union, 1e-9), -1.)
    best = np.argmax(iou,axis=1)
    return c, np.where(iou[np.arange(len(b)),best] >= 0.5, best, -1)


def detection_rows(matches, scores):
    classes, gt = matches
    s = np.asarray(scores,dtype=float)
    order = np.argsort(-s,kind="stable")
    eligible = order[gt[order] >= 0]
    _, first = np.unique(gt[eligible], return_index=True)
    tp = np.zeros(len(s),dtype=bool)
    tp[eligible[first]] = True
    return classes, s, tp


def ap50(records, gt_counts):
    """All-point VOC AP. Stable sort retains image order and original box order at score ties."""
    classes, scores, tp = [np.concatenate(x) for x in zip(*records)]
    out = []
    for c in range(1,21):
        ix = np.flatnonzero(classes == c)
        hits = np.cumsum(tp[ix[np.argsort(-scores[ix], kind="stable")]])
        if not gt_counts[c] or not len(hits):
            out.append(0.)
            continue
        recall = np.r_[0., hits / gt_counts[c], 1.]
        precision = np.r_[0., hits / np.arange(1,len(hits)+1), 0.]
        upper = np.maximum.accumulate(precision[::-1])[::-1]
        out.append(float(np.diff(recall) @ upper[1:]))
    return 100 * float(np.mean(out))


def score_set(rows, heads):
    gt = np.sum([r["counts"] for r in rows],axis=0)
    y = np.stack([r["y"] for r in rows])
    ap = {k:ap50([r["detections"][k] for r in rows],gt) for k in dict.fromkeys(DET[h] for h in heads)}
    result = {}
    for h in heads:
        key = "none" if h == "historical" else h
        pred = np.stack([r["cls"][key] for r in rows])
        tp = ((y==1)&pred).sum(0)
        den = 2*tp + ((y==-1)&pred).sum(0) + ((y==1)&~pred).sum(0)
        f1 = float(100*np.divide(2*tp,den,out=np.zeros(20),where=den>0).mean())
        cm = np.sum([r["cm"][key] for r in rows],axis=0)
        diag = cm.diagonal()
        union = cm.sum(0)+cm.sum(1)-diag
        iou = float(100*np.mean(diag[union>0]/union[union>0]))
        apv = ap[DET[h]]
        result[h] = dict(macro_f1=f1,map50=apv,miou=iou,mean=(f1+apv+iou)/3)
    return result


def load_ledger(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["id"] in rows:
                raise ValueError(f"Duplicate validation ID in {path}")
            geom = {k:static_matches(x,r["gt"]) for k,x in r["boxes"].items()}
            d = {k:detection_rows(geom[k[0]],v["scores"]) for k,v in r["detection"].items()}
            cm, cls = {}, {}
            for h,v in r["variants"].items():
                a = np.zeros(441,dtype=np.int64)
                j,n = v["cm"]
                a[j] = n
                cm[h] = a.reshape(21,21)
                cls[h] = np.asarray(v["cls"],dtype=bool)
            counts = np.bincount(np.asarray(r["gt"]["labels"],dtype=int),minlength=21)
            rows[r["id"]] = {"counts":counts, "y":np.asarray(r["y"]), "detections":d, "cm":cm, "cls":cls}
    return rows


def compare(metrics, selected):
    b,h = selected
    checks = {"同骨干原任务头":(b,"none"), "原骨干同组任务头":("baseline",h),
              "原骨干历史头":("baseline","historical"), "原骨干原任务头":("baseline","none")}
    return {tag:{s:{k:metrics[s][b][h][k]-metrics[s][x][y][k] for k in KEYS}
                 for s in metrics} for tag,(x,y) in checks.items()}


def choose(matrix, candidates):
    best = max(matrix[b][h]["mean"] for b,h in candidates)
    # Report actual ties. Fixed backbone/head iteration order determines the displayed representative.
    ties = [(b,h) for b,h in candidates if abs(matrix[b][h]["mean"]-best)<=1e-9]
    return ties[0],ties


def generate(root, split_path):
    ids = split_ids(split_path)
    full = json.loads((root/"mix_metrics.json").read_bytes())
    if set(full)!=set(BACK) or any(set(row)!=set(HEAD) for row in full.values()):
        raise ValueError("Expected the complete 63-cell score matrix")
    metrics = {k:{} for k in ("dev","hold","all")}
    ids_all = set(ids["dev"]) | set(ids["hold"])
    max_error = 0.
    for b in BACK:
        for part in metrics:
            metrics[part][b]={}
        for suffix, heads in (("heads",("none",*LOCAL)), ("historical",("historical",))):
            ledger = root/"rows"/f"{b}_{suffix}.jsonl.gz"
            rows = load_ledger(ledger)
            if set(rows)!=ids_all:
                raise ValueError(f"Split and ledger have different IDs in {ledger.name}")
            for part in metrics:
                ordered = list(rows) if part=="all" else ids[part]
                results = score_set([rows[i] for i in ordered],heads)
                metrics[part][b].update(results)
                if part=="all":
                    for h in heads:
                        for k in KEYS:
                            error = abs(results[h][k]-full[b][h][k])
                            max_error=max(max_error,error)
                            if error>1.e-8:
                                raise ValueError(f"Full-set reproduction mismatch for {b}/{h}/{k}: {error}")
    local = [(b,h) for b in BACK if b!="baseline" for h in LOCAL]
    historical = [(b,"historical") for b in BACK if b!="baseline"]
    every = [(b,h) for b in BACK for h in HEAD]
    selection = {}
    for key,part,pool in (("dev_local_mix","dev",local), ("dev_historical_mix","dev",historical),
                          ("full_63","all",every)):
        winner,ties = choose(metrics[part],pool)
        b,h=winner
        selection[key] = {"backbone":b,"heads":h,"ties":[list(x) for x in ties],"search_n":len(pool),
                          "selected_on":part, "scores":{p:v[b][h] for p,v in metrics.items()},
                          "paired_changes":compare(metrics,winner)}
    data = {"split_sha256":SPLIT_SHA, "split_ids":ids, "counts":{p:len(v) for p,v in ids.items()},
            "full_recomputed_max_abs_error_pp":max_error,
            "selection_tie_rule":"retain all within 1e-9 pp; first in fixed backbone/head order for contrast tables",
            "selections":selection,"metrics":metrics}
    lines = ["# 既有 157／158 张划分的分组复核",
             "沿用课程验证集的原开发组 157 张和留出组 158 张。从紧凑预测账本分别重新汇总两组分类 Macro-F1、检测 mAP50、分割 mIoU 和三项均分，"
             "使用原始难例处理、检测同类一对一匹配、全点 AP 和跨图累计分割混淆矩阵。",
             f"另将 315 张重新合算，63 个配置、4 项指标与既有全量记录的最大绝对误差为 {max_error:.2g} 个百分点。"
             "分类、AP 和 IoU 的汇总均具有非线性，全量分数应由全部预测共同计算。",
             "## 在开发组选择配置，再看另一组"]
    titles={"dev_local_mix":"42 组局部任务头混合中按开发组选优","dev_historical_mix":"6 组历史头混合中按开发组选优","full_63":"63 组全量冠军的分组表现"}
    fmt=lambda n:f"{n:.4f}"
    signed=lambda n:f"{n:+.4f}"
    for key, info in selection.items():
        b,h=info["backbone"],info["heads"]
        displayed = f"{BACK[b]}／{HEAD[h]}"
        lines.extend(["### "+titles[key],f"配置为 **{displayed}**。"
                      +(f"并列配置包括 {'、'.join(BACK[x]+'／'+HEAD[y] for x,y in info['ties'])}，表中按固定顺序展示第一项。" if len(info['ties'])>1 else ""),
                      table(["样本","分类","检测","分割","综合"],
                            [[label,*(fmt(info["scores"][p][k]) for k in KEYS)]
                             for p,label in (("dev","开发组 157"),("hold","留出组 158"),("all","全量 315"))]),
                      table(["比较对象","开发综合差","留出综合差","留出分类差","留出检测差","留出分割差","全量综合差"],
                            [[c,signed(com["dev"]["mean"]),signed(com["hold"]["mean"]),
                              *(signed(com["hold"][k]) for k in KEYS[:3]),signed(com["all"]["mean"])]
                              for c,com in info["paired_changes"].items()])])
    hdr = metrics["hold"]["baseline"]["historical"]["mean"]
    base = metrics["all"]["baseline"]["historical"]["mean"]
    lines += ["## 参照权重与解释范围",
              f"前表的“原骨干历史头”使用分割背景偏置和 FCOS 分层尺度校准。本轮重新汇总该原版的全量综合为 {fmt(base)}，"
              f"留出组为 {fmt(hdr)}。比较留出组时使用该组实际得分；历史报告记载的 85.4258 是全量分数。",
              "本次按既有划分做回顾性复核。方法开发、训练轮次选择及历次实验已接触这批验证图。"
              "这些配对差值描述两个已观测子集上的方向和幅度，独立泛化与统计显著性仍需额外证据。",
              f"split_check.json 保存 63 格的分组得分、选中配置、四组比较和两半完整 ID。原始划分文件 SHA-256 为 `{SPLIT_SHA}`。"]
    write(root/"split_check.json",json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    write(root/"分组复核.md","\n\n".join(lines)+"\n")
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=HERE)
    cli.add_argument("--split",type=Path)
    args=cli.parse_args()
    path=args.split or (args.root/"split.json" if (args.root/"split.json").is_file() else SPLIT_LOCAL)
    result=generate(args.root,path)
    print("Recomputed 63 configurations without inference; max full-score difference",
          result["full_recomputed_max_abs_error_pp"])
