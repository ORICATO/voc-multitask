"""Extract recorded three-task scores and inventory standalone diagnostic studies."""
import csv
import json
from pathlib import Path

ROOT = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
JOINT = ROOT / "三任务综合优化_单次前向"
CROSS = ROOT / "跨类别权重编程实验"
T10 = next((CROSS / "CloudStudio分割与P3权重编辑").glob("edit10_*"))
DEV_N = {"dev":157, "hold":158, "all":315}
MODES = {"native":("0000","原生推理"), "plant_assist":("1000","仅盆栽检测辅助"), "joint":("1111","完整联合推理")}
DATA = {"rows":[],"notes":[],"special":[]}

def load(f):
    return json.loads(f.read_bytes())

def record(f,loc,stage,weight,name,mode,split,values,scale=100.,without_plant=False):
    bits,mode_name = MODES[mode]
    metrics={k:float(values[src])*scale for k,src in (("cls","macro_f1"),("det","mAP50"),("seg","mIoU"),("score","mean"))}
    n=int(values["n"])
    assert n==DEV_N[split]
    assert abs(metrics["score"]-sum(metrics[k] for k in ("cls","det","seg"))/3)<1e-8
    DATA["rows"].append(dict(split="course_"+split+("_no_plant" if without_plant else ""),key=weight+"-"+bits,
                       family=stage,name=name+"｜"+mode_name,source=f.relative_to(ROOT).as_posix(),locator=loc,n=n,**metrics))

def special(path,name,detail):
    assert path.is_file()
    DATA["special"].append(dict(source=path.relative_to(ROOT).as_posix(),name=name,details=detail))

def from_summary(folder,stage,weights):
    f=folder/"output/summary.json"
    scores=load(f)["scores"]
    assert set(scores)==set(weights)
    for model,splits in scores.items():
        for split,modes in splits.items():
            for mode,data in modes.items():
                record(f,"scores."+model+"."+split+"."+mode, stage,*weights[model],mode,split,data)

base=("m-0000","第 21 轮原权重")
plant=("m-1100","C5 两通道＋盆栽分类偏置")
bg=("m-0010","分割背景偏置 −1")
f=JOINT/"output/summary.json"
data=load(f)
assert data["selected"]=={"cls":"box_and_mask","det":"box_mask","seg":"image_and_box"}
for s,records in data["scores"].items():
    for side,mode in [("incumbent","plant_assist"),("selected","joint")]:
        record(f,"scores."+s+"."+side,"三任务单次前向",*plant,mode,s,records[side])
from_summary(JOINT/"权重编程消融实验","第21轮与编辑权重的联合推理消融",{"original":base,"edited":plant})

candidate_path=ROOT/"课程原图方法消融实验/任务头候选消融/固定候选完整评分.csv"
with candidate_path.open(encoding="utf-8-sig",newline="") as stream:
    labels={r["候选ID"]:r["方法"] for r in csv.DictReader(stream)}
for prefix,folder,expected in [("a_","多头编辑对照","identity"),("b_","分割头编辑","background_minus100")]:
    folder=CROSS/folder
    source=folder/"output/selection.json"
    selection=load(source)
    assert selection["selected"]==expected
    for case,data in selection["development"].items():
        if case=="identity": weight,name=base
        elif case=="background_minus100": weight,name=bg
        else:
            id_=prefix+case
            weight,name="h-"+id_,labels[id_]
        record(source,"development."+case,"跨类别任务头选参",weight,name,"joint","dev",data)
    from_summary(folder,"跨类别任务头确认",{"baseline":base,"selected":bg if expected!="identity" else base})

weights={"original":base,"seg_only":("e10-seg","分割背景卷积方向 2%＋中心偏置校准"),
         "det_only":("e10-p3","仅 P3 检测尺度 −1%"),"combined":("e10-seg-p3","分割背景卷积方向 2%＋中心偏置校准＋P3 检测尺度 −1%")}
from_summary(T10,"分割方向与 P3 权重消融",weights)
prior=len(DATA["rows"])
f=T10/"output/scores.csv"
with f.open(encoding="utf-8-sig",newline="") as stream:
    for i,r in enumerate(csv.DictReader(stream),2):
        excl=r["classes"]=="without_pottedplant"
        assert excl or r["classes"]=="all_classes"
        record(f,f"第 {i} 行","分割方向与 P3 权重消融",*weights[r["case"]],r["mode"],r["split"],r,scale=1,without_plant=excl)
assert len(DATA["rows"])-prior==48

selection=JOINT/"output/selection.json"
grid=load(selection)["components"]
for task,metric,stage in [("cls","macro_f1","分类"),("det","mAP50","检测"),("seg","mIoU","分割")]:
    scored="、".join(f"{key} {100*result[metric]:.4f}" for key,result in grid[task].items())
    special(selection,"三任务联合推理开发网格｜"+stage,
            f"157 张课程开发图，C5＋盆栽分类偏置检查点，单任务 {metric}（百分制）。"+scored+"。联合入选方案另有三任务实测。")
special(CROSS/"开发集跨类别诊断.json","157 张开发图的跨类别误差诊断","按目标面积核对分类漏报、定位证据及分割前景误判；误差统计。")
audit=CROSS/"训练集类别与面积诊断"
special(audit/"逐类别与目标面积三类错误统计.csv","1,258 张训练图的类别×面积三类错误","图像类别漏判、框定位偏差和前景被判背景；另有分区及排除盆栽敏感性分析。")
special(audit/"levels/summary.json","小目标 FCOS 层归属与定位几何核对","训练图中有小框定位偏差的图像及参照框，逐层核对 P3–P7。")
special(audit/"margins_output/summary.json","训练集分割前景/背景分数差与敏感性","1,258 张训练图的分割方向试探与按类别/目标面积统计。")
special(T10/"output/det10.json","P3 尺度候选的训练 A/B 检测筛选","训练 A 637 张比较 0、−1%、+1%、−2%、+2%；训练 B 621 张验证 0、−1%，−1% 被保留作诊断消融，未通过采用门槛。")
special(T10/"output/seg_selection.json","背景方向与偏置候选的训练筛选","原模型、背景偏置 −0.50、背景方向 1%、2%；采用背景方向 2% 及中心偏置校准。")
special(T10/"小目标验证/locked_small_validation.json","锁定编辑后的小目标验证","315 张全部和 158 张留出图：小目标前景漏分、背景误报及小框匹配，含排除盆栽的敏感性口径。")
special(CROSS/"分割头编辑/分割留出集配对区间.json","仅分割头编辑留出集配对区间","158 张课程留出图的分割等配对检验；主成绩见同实验 summary.json。")
DATA["notes"]=[
    "三任务单次前向在既有 C5＋盆栽分类偏置权重上比较推理规则，incumbent 为仅盆栽检测辅助，selected 为完整联合；所选方案与后续矩阵配置可逐项匹配。",
    "跨类别多头和分割头开发候选由 selection.json 归档；17 候选消融后按相同编辑取值补测。多头阶段最终保留原始权重，分割阶段选择背景偏置 −1。",
    "分割方向 2% 及 P3 −1% 专项的 3 种推理模式取原始 summary.json，其中两种模式另在 scores.csv 给出全类与排除盆栽成绩；排除盆栽沿用同一批图及分割混淆矩阵。",
    "训练集面积及类别诊断、P3 与分割方向选参、锁定后的小目标核验与单项推理评分保留专项入口，不使用单任务成绩外推三任务名次。"
]
OUT=Path(__file__).with_suffix(".json")
OUT.write_text(json.dumps(DATA,ensure_ascii=False,indent=2),encoding="utf-8")
print("rank late",len(DATA["rows"]),len(DATA["special"]),OUT)
