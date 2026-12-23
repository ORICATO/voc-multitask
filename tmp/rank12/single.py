import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

root=Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
rows=[]
score="分（百分制）"
pct="%"
def emit(f,stage,split,setting,metric,value,unit,loc):
    assert math.isfinite(value),(f,loc,value)
    if unit==pct or unit==score: assert -1e-8 <= value <= 100.0000001,(metric,value)
    rows.append(dict(zip(("阶段","划分","方案","指标","值","单位","来源","定位"),
                         (stage,split,setting,metric,value,unit,f.relative_to(root).as_posix(),loc),strict=True)))
def get(f):
    return json.loads(f.read_bytes())
def measures(f,stage,split,setting,data,fields,loc):
    for k,title,unit in fields:
        if k not in data:continue
        value=float(data[k])
        emit(f,stage,split,setting,title,value*(100 if unit in (score,pct) else 1),unit,loc+"."+k)
plant=[("f1","盆栽 F1",score),("ap","盆栽 AP",score),("macro_f1","20 类分类 Macro-F1",score),
       ("precision","盆栽精确率",pct),("recall","盆栽召回率",pct),("tp","盆栽命中", "图"),
       ("fp","盆栽误报","图"),("fn","盆栽漏报","图"),("small_tp","小盆栽命中","图"),
       ("small_n","小盆栽正例","图"),("small_positive_total","小盆栽正例","图"),("small_recall","小盆栽召回率",pct)]

d=root/"第一阶段_盆栽分类头权重编辑/实验结果"
f=d/"selection.json"
data=get(f)
folds=list(csv.DictReader((d/"fold_results.csv").open(encoding="utf-8-sig",newline="")))
assert len(data["all_candidates"])==37 and len(folds)==185
for i,r in enumerate(data["all_candidates"]):
    matches=[row for row in folds if row['group']==r['group'] and int(row['index'])==r['index'] and not row['error']]
    assert len(matches)==r['valid_folds']==5
    for k in ('ap','f1','delta_norm'):
        assert math.isclose(statistics.mean(float(v[k]) for v in matches),r['mean_'+k],abs_tol=1e-10)
    name=f"{r['group']} · {r['rule']} · 参数 {r['setting']:g}"
    measures(f,"第一阶段盆栽分类头候选","训练集 5 折留折评估均值",name,r,
             [("mean_f1","盆栽 F1 折均",score),("mean_ap","盆栽 AP 折均",score),("mean_delta_norm","权重改变量范数折均","L2"),("valid_folds","有效折数","折")],f"all_candidates[{i}]")
f=d/"summary.csv"
for i,r in enumerate(csv.DictReader(f.open(encoding="utf-8-sig",newline="")),2):
    measures(f,"第一阶段盆栽分类头确认","课程原图 315 张",r["group"]+" · "+r["method"],r,plant,f"第 {i} 行")

f=root/"原图盆栽识别_权重编辑与检测辅助/results/selection.json"
for family,cs in get(f)["candidates"].items():
    for i,c in enumerate(cs):
        measures(f,"盆栽原图识别方案选参","课程开发集 157 张",family+" · "+c['name'],c["development"],plant,f"candidates.{family}[{i}].development")
for group in ("","补充实验"):
    f=root/"小盆栽误报约束_特征诊断与权重编辑"/group/"output/selection.json"
    s=get(f)
    stage="小盆栽误报约束"+("补充实验" if group else "第一轮")
    for key,name,record in [("baseline","原对照",s["baseline"])]+[(f"candidates[{i}]",q["name"],q) for i,q in enumerate(s["candidates"])]:
        measures(f,stage,"课程开发集 157 张",name,record['plant'],plant,key+".plant")

f=root/"三任务综合优化_单次前向/output/selection.json"
for task,(key,title) in {"cls":("macro_f1","20 类分类 Macro-F1"),"det":("mAP50","检测 mAP50"),"seg":("mIoU","语义分割 mIoU")}.items():
    for method,s in get(f)["components"][task].items():
        measures(f,"联合推理组件独立选参","课程开发集 157 张（C5＋盆栽偏置）",task+" · "+method,s,[(key,title,score)],"components."+task+"."+method)

d=next((root/"跨类别权重编程实验/CloudStudio分割与P3权重编辑").glob("edit10_*"))
f=d/"output/det10.json"
det=get(f)
seg_fields=[("miou","分割 mIoU",score),("small_class_macro_bg","小目标前景判背景率（类别宏平均）",pct),
            ("small_fg_to_bg","小目标前景判背景像素","像素"),("small_fg_pixels","小目标前景像素","像素"),
            ("bg_fpr","真实背景误报率",pct),("bg_to_fg","背景判前景像素","像素"),("true_bg","真实背景像素","像素")]
for part in ['A','B']:
    for method,data in det["scores_"+part].items():
        for population,sub in [("all","全部类别"),("excluding_plant","去盆栽")]:
            split=f"训练 {part}（{det['train_'+part+'_n']} 张）｜{sub}"
            name=("原尺度" if method=="0" else "P3 尺度 "+method+"%")
            loc="scores_"+part+"."+method+"."+population
            measures(f,"P3 尺度候选",split,name,data[population],[("mAP50","检测 mAP50",score)],loc)
            for size,size_name in [("small","小目标"),("medium","中目标"),("large","大目标")]:
                measures(f,"P3 尺度候选",split,name,data[population]["sizes"][size],
                         [("recall",size_name+"框召回率",pct),("net",size_name+"净增匹配框","框")],loc+".sizes."+size)
f=d/"output/seg_selection.json"
seg=get(f)
for method,data in seg['scores'].items():
    for subset,title in [('all','全部类别'),('without_pottedplant','去盆栽')]:
        measures(f,"分割方向训练筛选",f"训练 B（{len(seg['b_ids'])} 张）｜{title}",method,data[subset],seg_fields,"scores."+method+"."+subset)
f=d/"小目标验证/locked_small_validation.json"
val=get(f)
for part,part_name in [('all','课程原图 315 张'),('hold','课程留出集 158 张')]:
    for model,name in [('original','第 21 轮原权重'),('seg_only','分割背景方向 2%＋中心偏置')]:
        for subset,title in [('all','全部类别'),('without_pottedplant','去盆栽')]:
            measures(f,"锁定模型后的小目标分割验证",part_name+"｜"+title,name,val[part][model][subset],seg_fields,f"{part}.{model}.{subset}")
    for model,name in [('original_boxes','第 21 轮原权重'),('det_only_boxes','P3 尺度 −1%')]:
        sizes=val[part][model]
        for size,size_name in [('tiny','极小框'),('small','小框'),('medium','中框'),('large','大框')]:
            measures(f,"锁定模型后的小框匹配验证",part_name,name,sizes[size],
                     [('recall',size_name+'召回率',pct),('matched',size_name+'匹配数','框'),('total',size_name+'总数','框')],f"{part}.{model}.{size}")

fp=Path(__file__).with_suffix(".json")
fp.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
print("saved",len(rows),fp)
