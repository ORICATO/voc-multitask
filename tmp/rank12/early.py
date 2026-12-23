"""Extract archived pre-matrix experiments without averaging metrics across splits."""
import csv
import json
import statistics
import struct
from pathlib import Path

PROJECT=Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
BASE="m-0000-0000"
ASSIST="m-0000-1000"
rows,notes,special=[],[],[]


def read(path):
    return json.loads(path.read_bytes())


def output(split,key,name,family,metrics,source,locator,n):
    values = tuple(float(metrics[k]) for k in ("f1" if "f1" in metrics else "macro_f1","mAP50","mIoU"))
    assert all(0<=v<=1 for v in values)
    avg=statistics.mean(values)
    recorded=float(metrics.get("mean",avg))
    # Training CSV entries are originally rounded to 4 decimal places.
    assert abs(avg-recorded)<(0.00011 if split=="course_epochs" else 1e-8),(key,avg,recorded)
    rows.append(dict(split=split,key=key,name=name,family=family,cls=100*values[0],det=100*values[1],
                     seg=100*values[2],score=100*recorded,source=source.relative_to(PROJECT).as_posix(),locator=locator,n=n))


def extra(name,path,detail):
    special.append(dict(name=name,source=path.relative_to(PROJECT).as_posix(),details=detail))


def baseline():
    f=PROJECT/"第21轮 Cloud Studio 验证/metrics.json"
    output("course_all",BASE,"第21轮基线＋原生推理","基线复验",read(f),f,"epoch=21",315)
    log=PROJECT/"基线（不包括权重）/results/baseline_metrics.csv"
    with log.open(encoding="utf-8-sig",newline="") as src:
        for line,r in enumerate(csv.DictReader(src),2):
            output("course_epochs","epoch-"+r["epoch"],"训练第"+r["epoch"]+"轮","基线训练记录",r,log,f"第{line}行，epoch={r['epoch']}",315)
    best=log.with_name("baseline_best_metrics.json")
    output("course_epochs","epoch-21","训练第21轮","基线训练记录",read(best),best,"第21轮最佳检查点高精度记录",315)
    notes.append("训练50轮的 CSV 为 BF16 训练期间四位小数记录，综合分沿用原列。第21轮另有高精度训练归档；315张课程原图主排名使用 T4 FP32 配对实验，不混用两种评测口径。")
    extra("训练报告中另一次第21轮评价",log.with_name("baseline_summary.md"),"训练报告列独立评测摘要 0.8286 及日志 0.8289；对照实验统一使用后续 T4 FP32 验证的同设置分数。")


def stem():
    base=PROJECT/"共享骨干权重编程_三任务配对实验/results"
    for f in sorted((base/"evaluations").rglob("*.json")):
        phase,kind,variant=f.parts[-4:-1]
        cond=f.stem
        split=({"clean":"course_all","contrast":"course_contrast","noise":"course_noise"}[cond]
               if phase=="final" else "train192_"+cond)
        m=read(f)["metrics"]; n=int(m["n"]);assert n==(315 if phase=="final" else 192)
        if kind=="baseline": key,name=BASE,"第21轮基线＋原生推理"
        elif kind=="llm": key,name="stem-llm-"+variant,"共享首层卷积｜语言模型闭式编辑 "+str(int(variant.split("_")[-1]))+"%"
        else: key,name="stem-control-"+variant,"共享首层卷积｜手写规则 "+str(round(float(variant[1:])*100))+"%"
        output(split,key,name,"共享首层卷积配对实验",m,f,"metrics",n)
    notes.append("共享首层卷积的低对比度／高斯噪声各为同一315张原图的转换版本。192张来自训练集内部选参，不能替代验证集也不与157张课内开发子集合并。")


def early_key(n):
    return {"original":BASE,"baseline":BASE,"fusion_0.5":ASSIST}.get(n,"plant3-"+n)


def early_label(n):
    for prefix,nm in [("threshold_","盆栽分类阈值 "),("fusion_","原权重＋盆栽检测补判，框阈值 "),("fixed_","手写骨干 C5 八列编辑，强度 ")]:
        if n.startswith(prefix):return nm+n[len(prefix):]
    return {"original":"第21轮基线＋原生推理","baseline":"第21轮基线＋原生推理",
            "region_moderate":"语言模型 C5 编辑｜区域方向、中等强度","region_strong":"语言模型 C5 编辑｜区域方向、强",
            "region_context_moderate":"语言模型 C5 编辑｜区域与上下文、中等强度","region_context_strong":"语言模型 C5 编辑｜区域与上下文、强"}[n]


def f32(n):
    return struct.unpack("f",struct.pack("f",n))[0]


def edited_assist_f1(raw):
    stats=[[0,0,0] for _ in range(20)]
    for r in raw:
        for i,(truth,p) in enumerate(zip(r["labels"],r["probs"],strict=True)):
            if truth==0: continue
            yes=(f32(p)>=.5) or (i==15 and f32(r["det"])>=.5)
            a=stats[i]
            if truth==1:a[0 if yes else 2]+=1
            elif yes:a[1]+=1
    return statistics.mean(2*t/max(1,2*t+fp+fn) for t,fp,fn in stats)


def region():
    d=PROJECT/"原图盆栽识别_权重编辑与检测辅助/results"
    fam="原图盆栽阈值、检测辅助与区域骨干编辑"
    f=d/"dev_baseline_tasks.json"; dm=read(f);output("course_dev",BASE,early_label("baseline"),fam,dm,f,"原始三任务",157)
    sel=d/"selection.json"; candidates=read(sel)["candidates"]
    for family,items in candidates.items():
        for idx,c in enumerate(items):
            name=c["name"]
            if family in ("threshold","fusion"):
                # Only the plant classifier decision changes; the model forward and detection/segmentation are identical.
                m=dict(f1=c["development"]["macro_f1"],mAP50=dm["mAP50"],mIoU=dm["mIoU"])
                src,where=sel,f"candidates.{family}[{idx}].development.macro_f1；检测/分割来自同目录 dev_baseline_tasks.json"
            else:
                src=d/("dev_"+name+"_tasks.json");m=read(src);where="原始三任务"
            output("course_dev",early_key(name),early_label(name),fam,m,src,where,157)
    final=d/"final.json"
    for k,item in read(final)["methods"].items():
        name=item["name"]
        output("course_hold",early_key(name),early_label(name),fam,item["tasks"],final,"methods."+k+".tasks",158)
    combo="region_context_moderate"
    key=early_key(combo)+"-with-plant-assist"
    for s,tag,n in [("course_dev","dev_"+combo,157),("course_hold","hold_llm",158)]:
        src=d/(tag+".json");m=read(d/(tag+"_tasks.json"))
        raw=read(src)
        assert len(raw)==n
        output(s,key,early_label(combo)+"＋盆栽检测补判",fam,
               dict(f1=edited_assist_f1(raw),mAP50=m["mAP50"],mIoU=m["mIoU"]),src,
               "按逐图输出复核组合分类；检测和分割来自同名 _tasks.json",n)
    f=PROJECT/"编辑骨干加检测辅助_独立云端验证/output/summary.json"
    output("course_hold",key,early_label(combo)+"＋盆栽检测补判","组合专项独立云端实测",read(f)["tasks"],f,"tasks",158)
    notes.append("原图盆栽研究的 region_context_moderate 与完整消融矩阵的 c5_local_roi_gain12 是不同的骨干编辑。同一检查点开发阈值/补判仅改变图像级分类时，程序沿用其对应前向的检测、分割成绩；合并前向输出后没有逐图框/混淆矩阵的配置不取子集分数平均生成全量分。")


def plant_guard():
    root=PROJECT/"小盆栽误报约束_特征诊断与权重编辑"
    key_for=lambda name:{"baseline":ASSIST,"c5_local_roi_gain12":"m-1000-1000",
                         "c5_local_roi_gain12__budget":"m-1100-1000"}.get(name,"guard-"+name)
    def label(n):
        fixed="＋开发负例偏置校准" if n.endswith("__budget") else ""
        s=n.removesuffix("__budget")
        if s=="baseline": desc="原始权重"
        elif s.startswith("c5_local_"):
            method,mag=s.removeprefix("c5_local_").split("_gain")
            desc="池化前 C5 "+{"teacher":"局部教师方向","roi":"目标区域方向","paired":"成对差方向"}[method]+f"，增益 {mag}"
        else:
            technique,strength,guard=s.rsplit("_",2)
            desc="池化后分类头 "+{"roi":"目标区域方向","small_gap":"小目标整图方向","local_teacher":"局部教师方向"}[technique]+f"，{strength}，"+{"guard":"保护偏置","q995":"99.5%分位偏置"}[guard]
        return desc+fixed+"＋盆栽检测补判"
    for prefix in ("","补充实验"):
        d=root/prefix/"output";sf=d/"selection.json";data=read(sf)
        fam="小盆栽误报约束"+("补充实验" if prefix else "首次实验")
        output("course_dev",ASSIST,label("baseline"),fam,data["baseline"]["tasks"],sf,"baseline.tasks",157)
        for i,c in enumerate(data["candidates"]):
            output("course_dev",key_for(c["name"]),label(c["name"]),fam,c["tasks"],sf,f"candidates[{i}].tasks",157)
        ff=d/"final.json"; final=read(ff)
        if final["hold"]:
            for tag,name in (("baseline","baseline"),("selected",data["selected"])):
                output("course_hold",key_for(name),label(name),fam,final["hold"][tag]["tasks"],ff,"hold."+tag+".tasks",158)
            output("course_dev",key_for(data["selected"]),label(data["selected"]),fam,data["verified_development"]["tasks"],sf,"verified_development.tasks",157)
    extra("盆栽特征诊断、误报约束与接受判据",root/"实验报告.md","首次12个候选只在157张开发图评价，未触发留出评测；补充36个配置含复用项，接受的候选才进入158张留出。三任务结果已在各对应划分内列出。")


def phase1():
    f=PROJECT/"第一阶段_盆栽分类头权重编辑/实验结果/summary.csv"
    with f.open(encoding="utf-8-sig",newline="") as src:
        for x in csv.DictReader(src):
            data=f"315张；20类宏F1 {100*float(x['macro_f1']):.4f}，盆栽 F1 {100*float(x['f1']):.4f}，TP/FP/FN {x['tp']}/{x['fp']}/{x['fn']}，小目标 {x['small_tp']}/{x['small_positive_total']}。最终阈值0.5，A–E最终均等价于原分类头；该专项原表仅发布分类结果。"
            extra("第一阶段 "+x["group"]+"｜"+x["method"],f,data)
    extra("第一阶段五折选参与37项候选",f.with_name("fold_results.csv"),"训练数据内选参，记录分折盆栽指标；summary.csv 的 A–E 是最终 315 张锁定验证。独立回归文件 regression.json 核验 315 张检测输出与掩码。")
    extra("原图 C5 特征强弱定位",PROJECT/"原图盆栽识别_权重编辑与检测辅助/results/diagnostic/diagnosis.json","训练样本的正负局部特征诊断，用于选择骨干层。正式三任务评价在对应的开发/留出榜。")


if __name__=="__main__":
    baseline()
    stem()
    region()
    plant_guard()
    phase1()
    out=Path(__file__).with_name("early.json")
    out.write_text(json.dumps(dict(rows=rows,notes=notes,special=special),indent=2,ensure_ascii=False),encoding="utf-8")
    from collections import Counter
    print(Counter(r['split'] for r in rows),len(rows),len(special))
