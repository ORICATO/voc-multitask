"""Verify a freshly returned single-group Cloud Studio run, then deliver its files."""
import hashlib
import json
import math
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
COURSE = Path("大作业")
OLD = COURSE / "原图盆栽识别_权重编辑与检测辅助"
RESULTS = OLD / "results"
DEST = COURSE / "编辑骨干加检测辅助_独立云端验证"
BJ = timezone(timedelta(hours=8))
WEIGHTS_SHA = "b4b1f9e8acfd549ba2768640fd4b4b26a45657fbb4bf29bc985a7e1dede65537"
SPLIT_SHA = "59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a"


def require(check, description):
    if not check:
        raise ValueError(description)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name):
    return json.loads((RESULTS/name).read_bytes())


def decision(row):
    present = [v >= .5 for v in row["probs"]]
    present[15] |= row["det"] >= .5
    return present


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


def verify(archive):
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "Archive CRC")
        files = {name:z.read(name) for name in ("output/rows.json", "output/summary.json", "cloud.log")}
    files["run_single.py"] = (HERE / "run_single.py").read_bytes()
    files["plant_inference.py"] = (OLD / "复现程序/plant_inference.py").read_bytes()
    summary, rows = (json.loads(files[k]) for k in ("output/summary.json", "output/rows.json"))
    log = files["cloud.log"].decode("utf-8").splitlines()
    done = [json.loads(line.split(" ",1)[1]) for line in log if line.startswith("FRESH_COMBO_DONE ")]
    require(done == [summary], "Summary differs from the cloud log")
    require(summary["runner_sha256"] == sha(files["run_single.py"]) and
            summary["fusion_sha256"] == sha(files["plant_inference.py"]) and
            summary["rows_sha256"] == sha(files["output/rows.json"]), "Script or rows SHA-256")
    require(summary["checkpoint_sha256"] == WEIGHTS_SHA == file_sha(RESULTS / "llm_edited.pt"), "Checkpoint SHA")
    require(summary["split_sha256"] == SPLIT_SHA == file_sha(RESULTS / "split.json"), "Split SHA")
    require(summary["group"]=="llm_edited_backbone_plus_fcos" and summary["candidate"]=="region_context_moderate",
            "Tested candidate")
    require(summary["class_threshold"]==summary["fusion_detection_threshold"]==0.5 and
            summary["precision"]=="FP32" and summary["n"]==158, "Evaluation protocol")
    batches = [8]*19+[6]
    require(summary["forward_calls"] == 20 and summary["forward_batch_sizes"] == batches, "Forward count")
    expected_batches = [(n,sum(batches[:n])) for n in range(1,len(batches)+1)]
    batch_log = [tuple(map(int,m.groups())) for line in log
                 if (m:=re.fullmatch(r"FRESH_FORWARD (\d+) (\d+)",line))]
    require(batch_log == expected_batches, "Batch log")
    require(f"START {summary['started_utc']} {summary['gpu']} {WEIGHTS_SHA}" in log, "Start marker")
    require(any(line.startswith("Finished independent forward ") for line in log), "Finish marker")
    start, end = [datetime.fromisoformat(summary[k]).astimezone(BJ) for k in ("started_utc","ended_utc")]
    require(end>=start and summary["elapsed_seconds"]>=0,"Timestamps")
    ids, previous, baseline = read("split.json")["hold"],read("hold_llm.json"),read("hold_baseline.json")
    require(len(rows)==len(set(ids))==158 and all([x["id"] for x in group]==ids
            for group in (rows,previous,baseline)), "Image IDs")
    matched, plant_matched, probdiff, detdiff = 0,0,0.,0.
    by_class=[[0,0,0] for _ in range(20)]
    tallies = dict(tp=0,fp=0,fn=0,tn=0,ignored=0,small_n=0,small_tp=0)
    remaining, original_missed = [],[]
    gains, added_fp, lost_tp, removed_fp = [],[],[],[]
    for new,old,base in zip(rows,previous,baseline):
        require(new["labels"]==old["labels"]==base["labels"] and new["small"]==old["small"]==base["small"],"Labels")
        require(all(len(new[k])==20 for k in ("labels","probs","decisions")) and
                all(type(x) is bool for x in new["decisions"]) and new["decisions"]==decision(new) and
                new["decision"]==new["decisions"][15] and new["label"]==new["labels"][15]
                and new["prob"]==new["probs"][15], "Fresh decisions")
        expected = decision(old)
        matched += sum(a==b for a,b in zip(new["decisions"],expected))
        plant_matched += int(new["decision"]==expected[15])
        probdiff=max(probdiff,*(abs(a-b) for a,b in zip(new["probs"],old["probs"])))
        detdiff=max(detdiff,abs(new["det"]-old["det"]))
        for index,(y,p) in enumerate(zip(new["labels"], new["decisions"])):
            if y:
                counts=by_class[index]
                counts[0]+=int(y==1 and p); counts[1]+=int(y==-1 and p); counts[2]+=int(y==1 and not p)
        y,p,iid=new["label"],new["decision"],new["id"]
        tally = "ignored" if y==0 else (("tp" if p else "fn") if y==1 else ("fp" if p else "tn"))
        tallies[tally]+=1
        was=decision(base)[15]
        if new["small"]:
            tallies["small_n"]+=1
            tallies["small_tp"]+=int(p)
            if not p: remaining.append(iid)
            if not was: original_missed.append((base,new))
        if y and was!=p:
            bucket=(gains if p else lost_tp) if y==1 else (added_fp if p else removed_fp)
            bucket.append(iid)
    plant=summary["plant"]; tasks=summary["tasks"]
    require(all(v==plant[k] for k,v in tallies.items()) and remaining==plant["small_fn_ids"], "Plant counts")
    tp,fp,fn=(plant[k] for k in ("tp","fp","fn"))
    require(close(plant["f1"],2*tp/max(1,2*tp+fp+fn)) and close(plant["recall"],tp/max(1,tp+fn))
            and close(plant["precision"],tp/max(1,tp+fp)), "Plant scores")
    macro = sum(2*t/max(1,2*t+f+n) for t,f,n in by_class)/20
    require(close(tasks["f1"],macro) and all(0<=tasks[k]<=1 for k in ("f1","mAP50","mIoU")) and
            close(tasks["mean"],(tasks["f1"]+tasks["mAP50"]+tasks["mIoU"])/3), "Task metrics")
    orig=read("final.json")["methods"]["fusion"]
    previous_tasks=read("hold_llm_tasks.json")
    def row(name,p,t):
        return (f"| {name} | {p['tp']} / {p['fp']} / {p['fn']} | {p['small_tp']}/{p['small_n']} | "
                f"{p['f1']:.4f} | {t['f1']:.4f} | {t['mAP50']:.4f} | {t['mIoU']:.4f} |")
    report=["# 编辑骨干＋检测辅助分类 · 独立云端验证","",
            f"Cloud Studio 实际运行的北京时间为 {start:%Y-%m-%d %H:%M:%S} 至 {end:%Y-%m-%d %H:%M:%S}，"
            f"耗时 {summary['elapsed_seconds']:.1f} 秒。使用 {summary['gpu']}、PyTorch {summary['torch']} 和 FP32。",
            "", "加载第 21 轮基础上编辑的完整检查点 `region_context_moderate` 后，程序从课程数据集读取 158 张留出原图。"
            "模型前向钩子记录到 20 个批次，前 19 批各 8 张、最后 1 批 6 张。每批使用同一模型的分类和检测输出，"
            "盆栽分类概率或后处理后的最高盆栽检测分达到 0.5 时，将图像级标签判为阳性。"
            "程序当场累积分类、检测和分割指标。","","## 验证结果","",
            "| 方案 | 盆栽 TP / FP / FN | 小盆栽命中 | 盆栽 F1 | 20 类宏 F1 | 检测 mAP50 | 分割 mIoU |",
            "|---|---:|---:|---:|---:|---:|---:|",row("原骨干＋检测辅助（上轮）",orig["plant"],orig["tasks"]),
            row("编辑骨干＋检测辅助（本次独立运行）",plant,tasks),"",
            f"本次盆栽分类精确率 {plant['precision']:.4f}，召回率 {plant['recall']:.4f}，"
            f"TN 为 {plant['tn']}，盆栽困难标签 {plant['ignored']} 张。与原骨干加检测辅助相比，"
            f"找回 {len(gains)} 张漏报，新增 {len(added_fp)} 张误报，丢失 {len(lost_tp)} 张原真阳性，消除 {len(removed_fp)} 张原误报。",
            "","## 上轮漏掉的两张小盆栽","","| 原图 | 原骨干分类 / 检测 | 本次分类 / 检测 | 本次图像级判定 |",
            "|---|---:|---:|---|"]
    require(len(original_missed)==2,"Original missed small positives")
    for b,n in original_missed:
        iid=n["id"]
        report.append(f"| [{iid}](../VOCdataset/trainval/trainval_images/{iid}.jpg) | "
                      f"{b['prob']:.4f} / {b['det']:.4f} | {n['prob']:.4f} / {n['det']:.4f} | "
                      f"{'命中' if n['decision'] else '漏报'} |")
    report+=["","## 新前向与此前复算的逐图核对","",
             f"对照上次保存的编辑模型逐图输出，20 类分类判定一致 {matched:,}/3,160 项，其中盆栽一致 {plant_matched}/158 项。"
             f"分类概率最大绝对差为 {probdiff:.9g}，最高盆栽检测分最大绝对差为 {detdiff:.9g}。"
             f"检测 mAP50 的绝对差为 {abs(tasks['mAP50']-previous_tasks['mAP50']):.9g}，"
             f"分割 mIoU 的绝对差为 {abs(tasks['mIoU']-previous_tasks['mIoU']):.9g}。"
             "这批图片和标签与上次相同，该核对用于检验完整推理流程的可复现性。","",
             "[云端日志](cloud.log) · [运行摘要](output/summary.json) · [158 张逐图输出](output/rows.json) · "
             "[单组运行脚本](run_single.py) · [检测辅助分类函数](plant_inference.py)","",
             f"权重 SHA-256 为 `{WEIGHTS_SHA}`。划分 SHA-256 为 `{SPLIT_SHA}`。"
             "已核对逐图文件、两份运行代码的 SHA-256，并逐项比对云端日志中的运行摘要和批次数。"]
    files["独立运行记录.md"]=("\n".join(report)+"\n").encode()
    return files


def deliver(files):
    if DEST.exists():
        require(all((DEST/name).is_file() and (DEST/name).read_bytes()==data for name,data in files.items()),
                "Existing delivery differs; preserving previous files")
        return
    with tempfile.TemporaryDirectory(dir=COURSE) as temp:
        staging=Path(temp)/"delivery"
        for name,data in files.items():
            path=staging/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        staging.rename(DEST)


if __name__=="__main__":
    source=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"retrieved.zip"
    payload=verify(source)
    deliver(payload)
    print(payload["独立运行记录.md"].decode())
