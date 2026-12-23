import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
OUTPUT = ROOT / "全部实验综合评分排名"
FIELDS = ("score", "cls", "det", "seg")
HEAD = ["综合分", "分类 Macro-F1", "检测 mAP50", "分割 mIoU"]
SPLITS = {
    "course_all": "课程原图 · 全量", "course_dev": "课程原图 · 开发", "course_hold": "课程原图 · 留出",
    "course_contrast": "课程低对比度", "course_noise": "课程高斯噪声",
    "course_all_no_plant": "排除盆栽 · 全量", "course_dev_no_plant": "排除盆栽 · 开发", "course_hold_no_plant": "排除盆栽 · 留出",
    "train192_clean": "训练内 192 张 · 原图", "train192_noise": "训练内 192 张 · 噪声", "train192_contrast": "训练内 192 张 · 低对比度",
    "coco": "COCO 2017 val · 20 类映射", "course_epochs": "基线训练验证 · 各轮",
}
EXTERNAL = ROOT / "外部数据集评测_COCO与PennFudan"
METHODS = {"original_native": "第 21 轮原权重｜原生推理", "original_joint": "第 21 轮原权重｜完整联合推理",
           "edited_native": "分割背景偏置 −1＋五层检测尺度修正｜原生推理", "edited_joint": "分割背景偏置 −1＋五层检测尺度修正｜完整联合推理"}
notes, special, raw, penn = [], [], [], []


def external():
    for subfolder, machine in [("CloudStudio_T4", "Cloud Studio T4"), ("", "本机 RTX 4070 Ti SUPER")]:
        for dataset, part in [("coco","COCO"), ("penn","PennFudan")]:
            path = EXTERNAL / subfolder / (dataset if subfolder else part) / "scores.csv"
            source = path.relative_to(ROOT).as_posix()
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for j, r in enumerate(csv.DictReader(stream), 2):
                    code = r["case"]
                    if dataset == "penn":
                        penn.append([machine,METHODS[code],170,*[float(r[k]) for k in ("image_recall_pct","AP50_pct","person_IoU_pct")],source,code])
                    else:
                        raw.append(dict(split="coco", key=code, name=METHODS[code], n=5000, source=source,
                                        locator=f"第 {j} 行（{machine}）", family="COCO 外部评测",
                                        **{k:float(r[m]) for k,m in zip(FIELDS,("mean","macro_F1","mAP50","mIoU"))}))


def represent(records):
    groups = defaultdict(list)
    for r in records:
        assert all(isinstance(r[k],(float,int)) and 0 <= r[k] <= 100 for k in FIELDS), r
        assert abs(r["score"] - sum(r[k] for k in FIELDS[1:])/3) < 0.021, r
        groups[(r["split"],r["key"])].append(r)
    splits = defaultdict(list)
    warnings = []
    for (s,key),group in groups.items():
        best = next((r for r in group if s == "course_epochs" and r["source"].endswith("baseline_best_metrics.json")), group[0])
        assert len({str(r.get("n","")) for r in group}) == 1, (s,key,[(r["source"],r["n"]) for r in group])
        diff = max(abs(r[f]-best[f]) for f in FIELDS for r in group)
        if diff > 0.00015:
            warnings.append([s,key,diff,[(r["source"],r["locator"],r["score"]) for r in group]])
        splits[s].append({**best, "obs":len(group)})
    for s, group in splits.items():
        group.sort(key=lambda r:(-round(r["score"],4), -r["score"], r["key"]))
        last, rank = None, 0
        for index, row in enumerate(group,1):
            number = round(row["score"],4)
            if number != last:
                rank, last = index, number
            row["rank"] = rank
    print("DIFFERENT",json.dumps(warnings,ensure_ascii=False)[:5000])
    return splits, warnings


def sheet(name,title,note,headers,widths,rows,numeric=None,rank=None):
    data = dict(name=name,title=title,note=note,headers=headers,widths=widths,rows=rows,numeric=numeric or [])
    if rank is not None:
        data["rankColumn"] = rank
    assert len(set(headers))==len(headers) and len(widths)==len(headers) and all(len(r)==len(headers) for r in rows),name
    return data


def ranking_sheet(splits, name, title, codes, note):
    body = []
    for code in codes:
        for r in splits[code]:
            body.append([r["rank"],*[r[k] for k in FIELDS],r["name"],SPLITS.get(code, code),r["n"],r["family"],r["key"],r["obs"]])
    return sheet(name,title,note,["名次",*HEAD,"实验配置","评测口径","图像数","实验系列","配置编号","来源记录数"],
                 [9,14,17,17,16,92,32,12,34,40,15],body,[1,2,3,4],0)


def label_splits():
    for source in ("early","late","matrix"):
        data = json.loads((HERE/(source+".json")).read_text(encoding="utf-8-sig"))
        SPLITS.update(data.get("split_names",{}))


def md_table(headers, rows):
    esc = lambda x:str(x).replace("|","／").replace("\n"," ")
    return ["| "+" | ".join(headers)+" |", "|"+"|".join(["---"]*len(headers))+"|",
            *["| "+" | ".join(map(esc,r))+" |" for r in rows]]


def generate():
    for source in ["matrix","early","late"]:
        data = json.loads((HERE/(source+".json")).read_text(encoding="utf-8-sig"))
        raw.extend(data["rows"])
        notes.extend(data.get("notes",[]))
        special.extend(data.get("special",[]))
    label_splits()
    updates = {f"guard-{x}_guard__budget":f"guard-{x}_q995__budget" for x in
               ("roi_45","roi_90","small_gap_90","local_teacher_45","local_teacher_90")}
    for r in raw:
        if r["split"]=="course_dev" and r["key"] in updates:
            r["key"]=updates[r["key"]]
    notes.append("小盆栽误报约束开发实验中，有五对候选在最终偏置校准后得到逐元素相同的 FP32 权重，已合并。涉及 roi_45、roi_90、small_gap_90、local_teacher_45、local_teacher_90 的 guard 与 q995 两种初始偏置；来源表保留各自名称。small_gap_45 的两组相差一个 FP32 最小步长，分别保留。")
    external()
    splits,warnings = represent(raw)
    for key in splits:
        if key not in SPLITS:
            print("UNLABELLED",key)
    index = [(key,len(group),group[0]["name"],round(group[0]["score"],6)) for key,group in splits.items()]
    print("SPLITS",json.dumps(index,ensure_ascii=False))
    print("SPECIAL",len(special),str(special[:1])[:400])
    course = splits["course_all"]
    sheets = []
    primary = [
        ("课程原图总榜","课程原图全量实验排名","course_all","315 张原图 · VOC 20 类 · 按三任务等权综合分降序，同分按四位小数并列。"),
        ("课程开发集","课程原图开发集排名","course_dev","157 张原图 · 部分方法据此选参，不能与留出集成绩直接比较。"),
        ("课程留出集","课程原图留出集排名","course_hold","158 张原图 · 方法沿革与候选选择见证据索引，历史回顾性对比不等同于新的盲测。"),
    ]
    for name,title,code,note in primary:
        sheets.append(ranking_sheet(splits,name,title,[code],note))
    codes = list(splits)
    buckets = [
        ("课程干扰图", "第 21 轮与编辑模型的抗干扰结果", [s for s in codes if s in ("course_contrast","course_noise")], "低对比度与高斯噪声分别排名。"),
        ("训练内与诊断", "训练集内部评估与诊断", [s for s in codes if "train" in s and "epoch" not in s], "每个图像划分和评估口径内独立排名。训练内的开发及校准样本用于选参。"),
        ("排除盆栽", "排除盆栽后的跨类别消融", [s for s in codes if "no_plant" in s], "分类与检测各 19 类，分割计背景和 19 个前景类。"),
        ("训练逐轮", "基线训练 50 轮逐轮验证", [s for s in codes if "epoch" in s], "同一次训练各轮验证日志，按综合分排序；表中模型名称给出轮次。"),
        ("COCO", "COCO 2017 val 外部评测排名", ["coco"], "5,000 张图 · 映射至课程 20 类 · 采用 Cloud Studio T4 结果。本机复测也列入证据索引。"),
    ]
    used = {p[2] for p in primary}
    for name,title,keys,note in buckets:
        keys = [k for k in keys if k not in used]
        if keys:
            sheets.append(ranking_sheet(splits,name,title,keys,note))
            used.update(keys)
    other = [k for k in codes if k not in used]
    if other:
        sheets.append(ranking_sheet(splits,"其他划分","其他有完整三任务结果的评测",other,"各划分分别排名。"))
    sheets.append(sheet("Penn-Fudan","Penn-Fudan 行人专项评估","170 张行人图 · 分类只评图像级行人召回，保留其原定三项专项指标。",
                        ["运行环境","实验配置","图像数","行人图像召回","行人 AP50","行人前景 IoU","相对来源路径","运行编号"],
                        [27,64,12,18,16,18,88,22],penn,[3,4,5]))
    if special:
        sheets.append(sheet("专项与过程记录","专项实验、局部指标与过程记录","各条记录保留原始指标和实验用途，详见所列项目文件。",
                            ["实验或记录","实测结果与范围","相对来源路径"],[62,140,110],
                            [[r["name"],r["details"],r["source"]] for r in special]))
    if (HERE/"single.json").exists():
        stats=json.loads((HERE/"single.json").read_text(encoding="utf-8-sig"))
        detail=stats if isinstance(stats,list) else stats["rows"]
        single_cols=["阶段","划分","方案","指标","值","单位","来源","定位"]
        detail=[[d[h] for h in single_cols] if isinstance(d,dict) else d for d in detail]
        sheets.append(sheet("单指标选参明细","单项指标与候选参数","各项筛选记录独立展示，保持原始单位。请按阶段、划分与指标筛选。",
                            ["阶段","划分","方案","指标","数值","单位","来源","定位"],[40,36,54,46,19,24,106,82],detail,[4]))
    fmt_note = "综合分 =（分类 Macro-F1＋检测 mAP50＋分割 mIoU）/ 3，均为百分制。课程 315 张合并预测重新评估，各子集的宏指标不能直接平均。"
    dedup_note = "同一划分中，已核实权重与推理规则等价的配置只占一个名次。得分相同而配置不同的实验分别保留。名次按四位小数判并列，下一名跳位。"
    audit = "主榜优先采用完整消融矩阵或固定候选原始详细结果，外部评测优先采用 Cloud Studio T4。50 轮基线训练验证按训练日志单列，第 21 轮采用同次训练的高精度记录。来源索引保留同配置的历史记录和复测值。"
    note_rows = [["计分",fmt_note],["重复与并列",dedup_note],["来源",audit],["时间","汇总日期为 2026 年 12 月 6 日。"],
                 *[[SPLITS.get(s,s),f"{len(splits[s])} 个配置，本口径最高综合分 {splits[s][0]['score']:.4f}"] for s in codes],
                 *[["原始记录说明",n] for n in notes]]
    sheets.append(sheet("口径与覆盖","评分方法与各阶段收录范围","每条说明对应项目归档；所有工作表中的相对路径均以大作业目录为起点。",["项目","说明"],[41,175],note_rows))
    evidence = []
    for r in raw:
        evidence.append([SPLITS.get(r["split"],r["split"]),r["key"],r["name"],r["n"],*[r[k] for k in FIELDS],r["source"],r.get("locator",""),r["family"]])
    sheets.append(sheet("三任务成绩来源","三任务成绩与原文件定位","包含重复摘表、历史复跑及原始观测。可按配置编号和划分筛选，回查每一行的具体来源。",
                        ["评测口径","配置编号","实验配置","图像数",*HEAD,"项目内来源路径","行号或记录位置","系列"],
                        [32,38,86,12,15,17,17,16,100,95,33],evidence,[4,5,6,7]))
    (HERE/"sheets.json").write_text(json.dumps({"sheets":sheets},ensure_ascii=False,allow_nan=False),encoding="utf-8")
    (HERE/"audit.json").write_text(json.dumps({"counts":dict(Counter(r["split"] for r in raw)),"warnings":warnings,"index":index,
                    "main":[dict((k,r[k]) for k in ("rank","key","name",*FIELDS)) for r in course],"all_keys":codes},ensure_ascii=False),encoding="utf-8")
    OUTPUT.mkdir(exist_ok=True)
    display = lambda r:[r["rank"],r["name"],*[f'{r[k]:.4f}' for k in FIELDS]]
    winning = course[0]
    by_id = {r["key"]: r for r in course}
    baseline, joint = (by_id[k] for k in ("m-0000-0000","m-0000-1111"))
    lines = ["# 已完成实验综合评分排名","","2026 年 12 月 6 日 · 课程多任务视觉模型","","## 课程原图结论","",
        f"在相同的 315 张课程原图上，共找到 **{len(course)} 个有完整三任务评分的不同配置**。综合分最高的是 **{winning['name']}**，得分 **{winning['score']:.4f}**。第 21 轮原权重配原生推理为 {baseline['score']:.4f}，配完整联合推理为 {joint['score']:.4f}。最优配置相对两者分别提高 **{winning['score']-baseline['score']:.4f}** 和 **{winning['score']-joint['score']:.4f}** 个百分点。","","[下载可筛选的完整 Excel 工作簿](全部实验综合评分排名.xlsx)","","## 排名口径","",
        fmt_note,"",dedup_note,"",audit,"","课程全量包含开发 157 张和留出 158 张。历史方法曾据开发集选参。全量排名描述这 315 张图的实测结果；额外泛化证据见外部评测。","","## 主要对照在总榜中的位置","",
        *md_table(["总榜名次","方法配置",*HEAD],[display(by_id[k]) for k in ("m-0011-1111","m-0010-1111","m-1111-1111","m-0001-1111","m-0000-1111","m-0011-0000","m-1000-0000","m-0000-0000")]),
        "","固定原权重，启用完整联合推理提高 "+f"{joint['score']-baseline['score']:.4f} 分。固定完整联合推理，加入分割背景偏置与五层检测尺度修正使分类、检测、分割分别变化 {winning['cls']-joint['cls']:+.4f}、{winning['det']-joint['det']:+.4f}、{winning['seg']-joint['seg']:+.4f} 个百分点。","","## 各评测口径的覆盖范围","",
        *md_table(["评测口径","图像数","不同配置数","该口径最高综合分"],[[SPLITS.get(c,c),splits[c][0]["n"],len(splits[c]),f'{splits[c][0]["score"]:.4f}'] for c in codes]),
        "","Penn-Fudan 另列 4 个配置的云端及本机复测。其分类指标是行人图像召回率，原评测没有课程口径的三任务综合分。工作簿也收录只报告局部指标的历史实验。","","## 课程 315 张原图完整排名","",
        *md_table(["名次","方法配置",*HEAD],[display(r) for r in course]),"","## COCO 2017 val 完整排名","",
        *md_table(["名次","方法配置",*HEAD],[display(r) for r in splits["coco"]]),"",
        "工作簿按相同规则列出其余各划分的全表。「三任务成绩来源」给出项目内文件及行号或 JSON 记录位置，可定位每个名次的原始数值。「单指标选参明细」收录盆栽头五折选参、联合推理各组成项、P3 检测层和分割方向等专项结果。","","## 主要原始记录","",
        "- [256 组完整消融矩阵](../课程原图方法消融实验/含检测尺度的扩展消融/matrix_256.csv)",
        "- [固定任务头候选评分](../课程原图方法消融实验/任务头候选消融/固定候选完整评分.csv)",
        "- [第 21 轮 Cloud Studio 复评](<../第21轮 Cloud Studio 验证/metrics.json>)",
        "- [50 轮基线训练记录](../基线（不包括权重）/results/baseline_metrics.csv)",
        "- [COCO 云端评分](../外部数据集评测_COCO与PennFudan/CloudStudio_T4/coco/scores.csv) · [Penn-Fudan 云端评分](../外部数据集评测_COCO与PennFudan/CloudStudio_T4/penn/scores.csv)",""]
    (HERE/"实验综合分排名.md").write_text("\n".join(lines),encoding="utf-8-sig")


if __name__=="__main__":
    generate()
