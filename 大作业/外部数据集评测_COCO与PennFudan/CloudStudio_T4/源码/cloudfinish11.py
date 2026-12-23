"""Inspect a real T4 result archive and optionally publish its verified scorecard."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
PACK = HERE/"cloudpack"
PROJECT = Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
DEFAULT = PROJECT/"外部数据集评测_COCO与PennFudan"
RUN = "external11_cloud_20261205_125135_fyf280ra"
BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
SCALE_PROTOCOL_SHA = "4a45c97a2378a9405d0b841313120b583d679d0d4163b3185b960b0b6675772b"
DATA_SHA = {"coco":"4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
            "penn":"9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2"}
N = {"coco":5000,"penn":170}
CASES = {"original_native":"第 21 轮原权重＋原生推理","original_joint":"第 21 轮原权重＋联合推理",
         "edited_native":"编辑权重＋原生推理","edited_joint":"编辑权重＋联合推理"}
METRICS = {"coco":{"macro_F1":"分类 Macro-F1","mAP50":"检测 mAP50","mIoU":"分割 mIoU","mean":"综合分"},
           "penn":{"image_recall_pct":"图像级行人召回","AP50_pct":"行人框 AP50","person_IoU_pct":"行人前景 IoU"}}
DIRS = {"coco":"COCO","penn":"PennFudan"}
BASENAME = "外部数据集评测报告.md"
LOCAL_REPORT = "本机RTX4070TiSUPER_外部数据集评测报告.md"
FILES = {"completion.json","environment.json","cloud.log","data/data_integrity.json","cloud_stats.json"}
for section in N:
    for name in ("scores.json","scores.csv","per_class.csv","protocol.json","predictions.jsonl","dedup/overlap.json",
                 "dedup/excluded_ids.txt","dedup/external_images_sha256.txt","bootstrap.csv","diagnostics.json"):
        FILES.add(section+"/"+name)


def ck(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path,items):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=items[0].keys());writer.writeheader();writer.writerows(items)


def put(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        ck(digest(source)==digest(destination),"来源文件冲突 "+str(destination))
    else:
        shutil.copyfile(source,destination)


def build_stage(archives,stage):
    incoming=stage/"回传原包"
    incoming.mkdir()
    stats_rank=(-1,-1)
    packs=[]
    for zip_path in archives:
        h=digest(zip_path)
        put(zip_path,incoming/(h+".zip"))
        with zipfile.ZipFile(zip_path) as z:
            names=set(z.namelist())
            ck(len(names)==len(z.infolist()) and {"environment.json","completion.json"}<=names and names<=FILES,
               "不是本次实验回传格式 "+str(zip_path))
            ck(sum(v.file_size for v in z.infolist())<150*1024**2 and z.testzip() is None,"ZIP 体积或 CRC 错误")
            done=json.loads(z.read("completion.json"))
            env=json.loads(z.read("environment.json"))
            ck(PurePosixPath(done["cloud_run"]).name==RUN and env["cwd"]==done["cloud_run"],"云端 run ID 不符")
            ck("T4" in env["gpu"] and env["base_sha256"]==BASE_SHA,"设备或基线哈希不符")
            phase=json.loads(z.read("cloud_stats.json"))["status"] if "cloud_stats.json" in names else ""
            packs.append(dict(received_filename=zip_path.name,sha256=h,bytes=zip_path.stat().st_size,
                              zip_entries=len(names),bootstrap_state=phase,contains_cloud_ledgers="coco/predictions.jsonl" in names))
            for name in sorted(names):
                dst=stage/name
                if name=="cloud.log":
                    dst=stage/"日志"/(("统计_" if "cloud_stats.json" in names else "推理_")+h[:12]+".log")
                if name=="cloud_stats.json":
                    state=json.loads(z.read(name))
                    ck(state["cloud_run"]==done["cloud_run"],"云端统计回执与主任务不匹配")
                    rank=(sum(x=="complete" for x in state["steps"].values()),
                          {"basic":0,"partial":1,"complete":2}.get(state["status"],0))
                    if rank<stats_rank:
                        continue
                    if dst.exists():
                        dst.unlink()
                    stats_rank=rank
                dst.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=stage,delete=False) as t:
                    with z.open(name) as src:
                        shutil.copyfileobj(src,t)
                    tmp=Path(t.name)
                try:
                    put(tmp,dst)
                finally:
                    tmp.unlink()
    write_csv(incoming/"回传索引.csv",packs)


def verify(stage,project):
    done=read(stage/"completion.json")
    ck(set(done["datasets"])==set(N),"数据集列表不符")
    integ=read(stage/"data/data_integrity.json") if (stage/"data/data_integrity.json").is_file() else {}
    state=read(stage/"cloud_stats.json") if (stage/"cloud_stats.json").is_file() else {}
    if integ:
        ck(integ["coco"]["annotation_sha256"]=="e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
           "COCO 标注 SHA-256 不符")
    if state:
        ck(state["replicates"]==1000 and state["seed"]==20261205,"云端配对区间的重复次数或种子不符")
    audits={}
    for section,n in N.items():
        dest=stage/section
        dest.mkdir(exist_ok=True)
        proof=done["datasets"][section]
        scores=proof["scores"]
        ck(set(scores)==set(CASES),"四组外部成绩不完整")
        for r in scores.values():
            ck(all(math.isfinite(r[k]) and 0<=r[k]<=100 for k in METRICS[section]),"评分无效")
        counts=[]
        report=read(dest/"scores.json") if (dest/"scores.json").is_file() else {}
        if report:
            ck(digest(dest/"scores.json")==proof["scores_sha256"] and scores==report["scores"],"云端 scores.json 哈希或得分不符")
            ck((report.get("predictions_sha256") or report["prediction_sha256"])==proof["predictions_sha256"],"预测摘要不符")
            counts.append(report["count"] if section=="coco" else report["images_tested"])
        if integ:
            ck(integ[section]["archive_sha256"]==DATA_SHA[section],"数据归档 SHA-256 不符")
            counts.append(integ[section]["images"])
        if state:
            meta=state["datasets"][section]
            ck(all(meta[s]==proof[s] for s in ("scores_sha256","predictions_sha256")),"统计和主推理的摘要不符")
            counts.append(meta["images"])
        if (dest/"predictions.jsonl").is_file():
            ck(digest(dest/"predictions.jsonl")==proof["predictions_sha256"],"云端逐图文件 SHA-256 不符")
            with (dest/"predictions.jsonl").open("rb") as f:
                counts.append(sum(1 for _ in f))
        ck(counts and all(k==n for k in counts),"缺少可检验的完整样本数 "+section)
        if (dest/"scores.csv").exists():
            table=rows(dest/"scores.csv")
            ck(set(r["case"] for r in table)==set(CASES) and len(table)==4,"CSV 四组缺失")
            for r in table:
                ck(all(math.isclose(float(r[k]),scores[r["case"]][k],abs_tol=1.e-10,rel_tol=0) for k in METRICS[section]),"CSV 与云端完成记录评分不符")
        else:
            write_csv(dest/"scores.csv",[dict(case=k,**v) for k,v in scores.items()])
        per_class=dest/"per_class.csv"
        if section=="coco" and per_class.is_file():
            lines=rows(per_class)
            ck(len(lines)==80,"COCO 逐类表共需四组、每组 20 行")
            for case in CASES:
                group=[r for r in lines if r["case"]==case]
                ck(len({r["category"] for r in group})==len(group)==20 and
                   sum(int(r["gt_boxes"]) for r in group)==20631,"COCO 类别数或实例数不符")
                for col,key in [("macro_f1_component","macro_F1"),("AP50","mAP50"),("semantic_IoU","mIoU")]:
                    vals=[float(r[col]) for r in group]
                    if key=="mIoU":
                        vals.append(scores[case]["background_IoU"])
                    ck(math.isclose(sum(vals)/len(vals),scores[case][key],abs_tol=1e-8,rel_tol=0),
                       "云端逐类表未复现总分 "+case+" "+key)
        audits[section]=dict(images=n,ledger_returned=(dest/"predictions.jsonl").exists(),scores_json_returned=bool(report),
                             predictions_sha256=proof["predictions_sha256"])
    penn=stage/"penn/scores.json"
    if penn.is_file():
        doc=read(penn)
        ck(doc["annotated_boxes"]==doc["annotated_mask_instances"]==423,"云端行人框或掩码数不符")
        count_basis="云端评分原件"
    else:
        # A compact statistics ZIP supplies the verified cloud archive hash, allowing an independent annotation recount.
        ck(integ.get("penn",{}).get("archive_sha256")==DATA_SHA["penn"],"缺少云端行人标注证据")
        local=read(project/"PennFudan/scores.json")
        ck(read(project/"PennFudan/protocol.json")["archive_sha256"]==DATA_SHA["penn"] and
           local["annotated_boxes"]==local["annotated_mask_instances"]==423,"相同数据归档的标注数不符")
        count_basis="云端数据包 SHA-256 与本机逐项清点的官方标注包一致"
    expected_changes={"detection.scales":5,"segmentation.classifier.bias":1}
    pack=PACK/"external11_cloud_source.zip"
    with zipfile.ZipFile(pack) as z:
        src=z.read("evaluate11.py").decode("utf-8-sig")
        ck("edited.segmentation.classifier.bias[0].sub_(1.)" in src and "assert changes==" in src,"启动包背景编辑守卫不符")
        hist_raw=z.read("reference/scale8_protocol.json")
        ck(hashlib.sha256(hist_raw).hexdigest()==SCALE_PROTOCOL_SHA,"课程五层尺度协议哈希不符")
        historical=json.loads(hist_raw)
    protocols=[read(stage/s/"protocol.json") for s in N if (stage/s/"protocol.json").is_file()]
    for p in protocols:
        ck(p["baseline_sha256"]==BASE_SHA and p["historical_protocol_sha256"]==SCALE_PROTOCOL_SHA
           and p["changed_elements"]==expected_changes and p["edited_scales"]==historical["edited_scales"] and
           p["original_scales"]==historical["original_scales"] and p["settings"]==historical["settings"] and
           p["inference_rule_sha256"]==historical["source_sha256"]["overall_rules.py"],"云端编辑参数或推理协议不符")
    return done,dict(run_id=RUN,base_sha256=BASE_SHA,edited_scalars=6,changed_elements=expected_changes,
                     edited_scales=historical["edited_scales"],weight_basis="云端运行协议" if protocols else "已核对的启动包及六元素运行时断言",
                     penn_annotations=423,penn_count_basis=count_basis,datasets=audits)


def table(headers,data):
    return "\n".join(["| "+" | ".join(headers)+" |","| --- |"+" ---: |"*(len(headers)-1),
                      *["| "+" | ".join(map(str,row))+" |" for row in data]])


def summarize(stage,project,done,audit):
    env=read(stage/"environment.json")
    ds=done["datasets"]
    title="# 第 21 轮基线与课程最高方案的外部数据集评测"
    parts=[title]
    S=lambda d,k,c:ds[d]["scores"][c][k]
    D=lambda d,k,c:S(d,k,"edited_joint")-S(d,k,c)
    parts.append(f"Cloud Studio 的 {env['gpu']} 在 COCO 2017 val 全部 5,000 张图上运行了四组配置。课程最高方案相对第 21 轮原生基线，分类、检测、分割分别变化 **{D('coco','macro_F1','original_native'):+.2f}、{D('coco','mAP50','original_native'):+.2f}、{D('coco','mIoU','original_native'):+.2f} 个百分点**，综合分由 **{S('coco','mean','original_native'):.2f}** 变为 **{S('coco','mean','edited_joint'):.2f}**。在 Penn-Fudan 的 170 张行人图上，前景 IoU 由 **{S('penn','person_IoU_pct','original_native'):.2f}** 变为 **{S('penn','person_IoU_pct','edited_joint'):.2f}**。[云端完成记录](CloudStudio_T4/completion.json) · [设备和检查点](CloudStudio_T4/environment.json)")
    compare=[]
    for section in N:
        keys=list(METRICS[section])
        label="COCO 2017 val · 20 类" if section=="coco" else "Penn-Fudan · 行人专项"
        data=[[name,*[f"{S(section,k,case):.3f}" for k in keys]] for case,name in CASES.items()]
        for case in ("original_native","original_joint"):
            data.append(["完整方案相对"+CASES[case],*[f"{D(section,k,case):+.3f}" for k in keys]])
        parts.extend(["## "+label,table(["Cloud Studio 配置（百分制）",*METRICS[section].values()],data)])
        interval=stage/section/"bootstrap.csv"
        if interval.is_file():
            cis=rows(interval)
            expected={(case,k) for case in ("original_native","original_joint") for k in keys}
            ck(len(cis)==len(expected),"区间数不符")
            index={(r["comparison"].removeprefix("edited_joint minus "),r["metric"]):r for r in cis}
            ck(set(index)==expected,"区间指标或对照不符")
            ci_rows=[]
            for base in ("original_native","original_joint"):
                ci=[]
                for k in keys:
                    r=index[base,k];low,high=float(r["lower_95_points"]),float(r["upper_95_points"])
                    ck(math.isclose(float(r["delta_points"]),D(section,k,base),abs_tol=1e-8,rel_tol=0) and low<=high,
                       "云端区间中心或边界不符")
                    ci.append(f"[{low:+.2f}, {high:+.2f}]")
                ci_rows.append(["完整方案相对"+CASES[base],*ci])
            parts.extend([f"云端按整张图进行 1,000 次配对有放回抽样，以下为变化量的单项 95% 百分位区间（百分点），未作多重比较校正。[云端配对区间原件](CloudStudio_T4/{section}/bootstrap.csv)",
                         table(["Cloud Studio 配对区间",*METRICS[section].values()],ci_rows)])
            if section=="coco":
                z=index["original_joint","macro_F1"]
                low,high=float(z["lower_95_points"]),float(z["upper_95_points"])
                parts.append(f"保持联合推理后，编辑六个权重标量带来的分类变化为 {D(section,'macro_F1','original_joint'):+.3f} 个百分点，其区间"+("包含零。" if low<=0<=high else "整体高于零。" if low>0 else "整体低于零。")+
                             f"同一对照的检测、分割和综合分变化分别为 {D(section,'mAP50','original_joint'):+.3f}、{D(section,'mIoU','original_joint'):+.3f}、{D(section,'mean','original_joint'):+.3f} 个百分点。只在原始权重上启用联合推理，综合分变化为 {S(section,'mean','original_joint')-S(section,'mean','original_native'):+.3f} 个百分点。")
            else:
                summary=[]
                for k in ("AP50_pct","person_IoU_pct"):
                    z=index["original_native",k]
                    low,high=float(z["lower_95_points"]),float(z["upper_95_points"])
                    summary.append(METRICS[section][k]+"差值的区间"+("包含零" if low<=0<=high else "整体高于零" if low>0 else "整体低于零"))
                parts.append("完整方案与原生基线相比，"+"，".join(summary)+"。")
        else:
            parts.append("本次回传尚无该数据集的云端配对区间。")
        local=read(project/DIRS[section]/"scores.json")["scores"]
        for c in CASES:
            for k in keys:
                compare.append(dict(dataset=section,case=c,metric=k,T4=S(section,k,c),
                         RTX4070TiSUPER=local[c][k],T4_minus_RTX_points=S(section,k,c)-local[c][k]))
        parts.append(f"[云端分项评分](CloudStudio_T4/{section}/scores.csv)")
    diag=stage/"coco/diagnostics.json"
    if diag.is_file():
        d=read(diag)["classification"];a,b=d["original_native"],d["edited_joint"]
        parts.extend(["## COCO 改善与代价",f"在 20 类图像标签上，分类真阳性由 {a['tp']:,} 变为 {b['tp']:,}，漏报由 {a['fn']:,} 变为 {b['fn']:,}，误报由 {a['fp']:,} 变为 {b['fp']:,}。在没有映射类别常规目标的图片中，出现至少一个误报的图片由 {a['target_free_images_with_fp']} 张变为 {b['target_free_images_with_fp']} 张。[云端逐类诊断](CloudStudio_T4/coco/diagnostics.json)"])
    parts.extend(["## 模型与数据",
        "方案在外部评测前按课程原图消融成绩确定。此前 315 张课程原图上，第 21 轮原生基线综合分为 82.8830，原权重加联合推理为 85.2261，背景偏置、五层检测尺度修正并启用联合推理的方案为 85.4258。两套外部标注仅用于评测。[课程原图消融报告](../课程原图方法消融实验/课程原图方法消融实验报告.md)",
        f"从同一第 21 轮检查点出发，编辑分割头背景通道偏置（减 1）和检测头五个 FCOS 特征层的回归尺度，共 6 个标量。骨干和分类头共享。联合推理让分类读取框和掩码、检测用掩码调整框的排序、分割结合图像类别与检测框。图像尺寸为 512×512，分类阈值为 0.5，检测候选阈值为 0.05，NMS 阈值为 0.6，参数沿用课程实验。核验依据为{audit['weight_basis']}。[六项参数核验](CloudStudio_T4/archive_audit.json)",
        "COCO 的 20 个对应类别有 20,631 个常规实例；5,000 张中有 969 张没有映射类别的常规目标，仍参与评估。分类取 20 类 Macro-F1，检测取 20 类 VOC 全点插值 mAP50，分割对背景加 20 类取 mIoU，综合分为三项均值。群组目标单独处理；未映射的标注目标、群组像素及不同前景类的重叠像素在分割中忽略。课程原图和 COCO 采用各自的真实标注。[COCO 数据说明](https://cocodataset.org/#data-usage) · [映射与标注计数](COCO/annotation_stats_full.json)",
        f"Penn-Fudan 包含 423 个行人框和 423 个实例掩码（{audit['penn_count_basis']}）。所有图均含行人，因此单列图像级行人召回、框 AP50 和前景二值 IoU。外推范围受两处校园场景和不完整的其他类标签限制。两套测试图均与课程 2,273 张图片做过精确及近重复比对，均保留全部图片。[Penn-Fudan 作者说明](https://www.cis.upenn.edu/~jshi/ped_html/) · [COCO 去重](COCO/dedup/overlap.json) · [行人集去重](PennFudan/dedup/overlap.json)"])
    availability="；".join(DIRS[s]+(" 已归档云端逐图原件" if audit["datasets"][s]["ledger_returned"] else " 已归档逐图预测 SHA-256，原件保存在此次云端运行目录") for s in N)
    parts.append(availability+"。[归档校验记录](CloudStudio_T4/archive_audit.json)")
    write_csv(stage/"双机逐项对照.csv",compare)
    maxima={}
    diffrows=[]
    for s in N:
        subset=[r for r in compare if r["dataset"]==s]
        peak=max(subset,key=lambda r:abs(r["T4_minus_RTX_points"]))
        maxima[s]=dict(peak,absolute_points=abs(peak["T4_minus_RTX_points"]))
        diffrows.append([DIRS[s],len(subset),f"{abs(peak['T4_minus_RTX_points']):.6f}",CASES[peak["case"]],METRICS[s][peak["metric"]]])
    audit["maximum_score_differences"]=maxima
    parts.extend(["## 本机独立对照",f"本机 RTX 4070 Ti SUPER 对同一批图和同一套配置另做了一次全量前向。下表计算四组配置中各项评分的最大绝对差。表中差值基于未舍入的原始得分，单位为百分点。云端运行编号为 `{RUN}`。",
         table(["数据集","比较项数","最大绝对差","对应配置","对应指标"],diffrows),
         f"[双机逐项对照](CloudStudio_T4/双机逐项对照.csv) · [本机实验完整报告]({LOCAL_REPORT}) · [本机 COCO 证据](COCO/scores.csv) · [本机 Penn-Fudan 证据](PennFudan/scores.csv)"])
    return "\n\n".join(parts)+"\n"


def manifest(project):
    rows_out=[]
    for f in sorted(project.rglob("*")):
        if f.is_file() and f!=project/"SHA256.csv":
            rows_out.append(dict(path=f.relative_to(project).as_posix(),bytes=f.stat().st_size,sha256=digest(f)))
    fname=project/"SHA256.csv.partial"
    write_csv(fname,rows_out)
    os.replace(fname,project/"SHA256.csv")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives",type=Path,nargs="+",help="Actual returned brief, statistics, facts or full ZIP files")
    parser.add_argument("--project",type=Path,default=DEFAULT)
    parser.add_argument("--publish",action="store_true",help="Write the reviewed result to the course project")
    args=parser.parse_args()
    base=args.project.resolve()
    with tempfile.TemporaryDirectory(prefix="external11_review_") as folder:
        stage=Path(folder)/"CloudStudio_T4";stage.mkdir()
        build_stage(args.archives,stage)
        done,audit=verify(stage,base)
        report=summarize(stage,base,done,audit)
        (stage/"archive_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
        for f in ("external11_cloud_source.zip","cloud_stats_source.zip"):
            if (PACK/f).is_file():
                put(PACK/f,stage/"源码"/f)
        put(Path(__file__),stage/"源码"/Path(__file__).name)
        print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
        if not args.publish:
            print(report)
            return
        final=base/"CloudStudio_T4"
        old=base/BASENAME
        backup=base/LOCAL_REPORT
        if not backup.is_file():
            ck(old.is_file() and "本机全量对照" in old.read_text(encoding="utf-8-sig").splitlines()[0],"未找到本机原始报告，停止写入")
            put(old,backup)
        incoming=base/"CloudStudio_T4.pending"
        if final.exists():
            existing={p.relative_to(final).as_posix():digest(p) for p in final.rglob("*") if p.is_file()}
            expected={p.relative_to(stage).as_posix():digest(p) for p in stage.rglob("*") if p.is_file()}
            ck(existing==expected,"CloudStudio_T4 已有不同文件，未覆盖")
        else:
            ck(not incoming.exists(),"归档临时目录已存在")
            shutil.copytree(stage,incoming)
            incoming.rename(final)
        pending=old.with_suffix(".md.partial")
        pending.write_text(report,encoding="utf-8")
        os.replace(pending,old)
        manifest(base)
        print("PUBLISHED_VERIFIED_T4",final)


if __name__=="__main__":
    main()
