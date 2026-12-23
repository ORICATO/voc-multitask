"""Generate the Chinese experiment report from the verified compact results."""
import argparse
import csv
import json
from pathlib import Path

from verify10 import main as verify


CASES = {"original":"第 21 轮原权重", "seg_only":"仅分割候选", "det_only":"仅检测候选", "combined":"分割＋检测候选"}
MODES = {"native":"原生", "joint":"固定联合"}
SEG = {"identity":"原权重", "bias_minus050":"背景偏置 −0.50", "direction_001":"背景权重方向 1%", "direction_002":"背景权重方向 2%"}
METRICS = ("macro_f1","mAP50","mIoU","mean")


def load(path):
    return json.loads(path.read_bytes())


def table(head, rows):
    lists = [head,["---"]*len(head),*rows]
    return "\n".join("| " + " | ".join(map(str,row)) + " |" for row in lists)


def seg_guard(cur,base):
    failed=[]
    if cur["small_class_macro_bg"] >= base["small_class_macro_bg"]:
        failed.append("小目标漏分未减少")
    if cur["miou"] <= base["miou"]:
        failed.append("mIoU 未提高")
    if cur["bg_to_fg"] > base["bg_to_fg"]:
        failed.append("背景误报增加")
    return "、".join(failed) or "通过"


def det_guard(cur,base):
    s=cur["sizes"]
    failed=[]
    if s["small"]["net"] <= 0:
        failed.append("小框净匹配未增加")
    for k,label in (("medium","中框"),("large","大框")):
        if s[k]["net"]<0:
            failed.append(label+"匹配减少")
    if cur["mAP50"]<base["mAP50"]-1e-12:
        failed.append("mAP50 下降")
    return "、".join(failed) or "通过"


def make_report(path):
    out = path/"output"
    proto,summary,lock,seg,det = (load(out/name) for name in
        ("protocol.json","summary.json","selection.json","seg_selection.json","det10.json"))
    with (out/"scores.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows={(r["case"],r["split"],r["mode"],r["classes"]): r for r in csv.DictReader(stream)}
    which=summary["adopted_case"]
    pick=seg["diagnostic"]
    q=det["diagnostic_percent"]
    def scores(case,mode,split="all",group="all_classes",delta=False):
        x=rows[case,split,mode,group]
        original=rows["original",split,mode,group]
        if delta:
            return [f"{float(x[m])-float(original[m]):+.4f}" for m in METRICS]
        return [f"{float(x[m]):.4f}" for m in METRICS]
    display=[]
    for case,label in CASES.items():
        for mode,descr in MODES.items():
            display.append([label,descr,*scores(case,mode)])
    start=f"""# 课程原图三任务权重编辑实验

使用 Cloud Studio 的 {proto['gpu']} 在原始第 21 轮检查点上运行。分割候选为**{SEG[pick]}**，检测候选为 **P3 尺度 {q:+d}%**。按训练集选参规则，最终采用**{CASES[which]}**。四组消融都实际执行了前向，包括未通过训练条件的候选。以下任务指标均用百分制表示，差值单位为百分点。

## 315 张课内验证原图

分类采用 20 类 Macro-F1，检测采用 mAP50，分割采用含背景的 21 类 mIoU。综合分为三项均值。同一检查点在同一批原图上分别使用原生推理和冻结的三任务联合规则。

"""
    parts=[start,table(["检查点","推理","分类 F1","检测 mAP50","分割 mIoU","综合分"],display)]
    parts.extend(["\n## 按训练规则采用的模型\n",
        "下表仅比较被采用的检查点与原权重，推理规则保持相同。留出集有 158 张图，另 157 张为先前的开发集。这两个划分曾在此前实验中使用。本轮选参仅用训练图，315 张合并评分按原顺序重新计算。",
        table(["数据","推理","模型或差值","分类 F1","检测 mAP50","分割 mIoU","综合分"],[
            [ds,lab,desc,*scores(case,mode,split,delta=diff)]
            for split,ds in (("all","全量 315"),("hold","留出 158")) for mode,lab in MODES.items()
            for case,desc,diff in ((which,"采用后",False),(which,"相对原权重",True))]),
        "\n## 排除盆栽后的消融\n",
        "保留相同图像和预测，从逐类评分的均值中去掉盆栽。分割保留背景类和完整混淆矩阵，因此盆栽像素与其余类别间的混淆仍会影响这些类别的交并比。",
        table(["检查点（315 张）","推理","分类 F1","检测 mAP50","分割 mIoU","综合分"],
              [[label,lab,*scores(case,mode,group="without_pottedplant")] for case,label in CASES.items() for mode,lab in MODES.items()])])
    train=[]
    for group,glabel in (("all","全部"),("without_pottedplant","去盆栽")):
        base=seg["scores"]["identity"][group]
        for name,label in SEG.items():
            cur=seg["scores"][name][group]
            changes=[100*(cur[k]-base[k]) for k in ("small_class_macro_bg","miou","bg_fpr")]
            verdict=seg_guard(cur,base) if name!="identity" and group=="all" else "—"
            train.append([glabel,label,f"{100*cur['small_class_macro_bg']:.4f} ({changes[0]:+.4f})",
                         f"{100*cur['miou']:.4f} ({changes[1]:+.4f})",f"{cur['bg_to_fg']:,} ({cur['bg_to_fg']-base['bg_to_fg']:+,d})",
                         f"{100*cur['bg_fpr']:.4f} ({changes[2]:+.4f})",verdict])
    parts.extend(["\n## 分割权重的训练集选参\n",
        f"训练 A 组 637 张。{seg['fit']['n_images_with_pairs']} 张提供了 {seg['fit']['pairs_total']:,} 对可匹配的前景和背景像素。每个框最多取 8 个误判像素，每图每类最多 16 个。对照像素来自同一张图，最高分前景类别与背景分数差的分组均相同。各有支持的类别等权确定方向，仅改变分割输出层的背景权重行和相应偏置。另设只改偏置的对照。",
        "训练 B 组 621 张。小目标的面积低于原图的 5%。先计算每个有支持类别的小目标前景判背景率，再取等权均值。入选须同时满足小目标漏分率下降、全图 mIoU 提高、真实背景误报数不增加。括号中是相对同组原权重的差值。仅全类别结果用于选参。",
        table(["类别","分割候选","小目标漏分率 %（差值）","mIoU（差值）","背景误报像素（净增）","背景误报率 %（差值）","入选检查"],train)])
    dt=[]
    for split,label in (("scores_A","A"),("scores_B","B")):
        layer=det[split]
        for n in sorted(layer,key=lambda x:(int(x)!=0,int(x))):
            for key,group in (("all","全部"),("excluding_plant","去盆栽")):
                # All-class grid on A and the two locked choices on B including sensitivity.
                if label=="A" and key!="all":
                    continue
                entry,base=layer[n][key],layer["0"][key]
                s=entry["sizes"]
                p=entry["mAP50"]*100
                dt.append([label,group,f"{int(n):+d}%",f"{p:.4f} ({p-base['mAP50']*100:+.4f})",
                          f"{s['small']['gained']} / {s['small']['lost']} / {s['small']['net']:+d}",
                          f"{s['tiny']['net']:+d} / {s['medium']['net']:+d} / {s['large']['net']:+d}",
                          det_guard(entry,base) if n!="0" and key=="all" else "—"])
    parts.extend(["\n## 检测权重的训练集选参\n",
        "检测仅修改最高分辨率 P3 特征层的一个尺度参数。先在 A 组比较 0%、±1%、±2% 并锁定一个非零候选，再在 B 组独立评估。两个组均要求小框净命中增加、中框和大框各自的命中数不下降、mAP50 不下降。极小框占图小于 0.5%，属于小框子集。",
        table(["训练组","类别","P3 尺度变动","mAP50（差值）","小框新增 / 丢失 / 净增","极小 / 中 / 大框净增","入选检查"],dt),
        "\n## 数据与检查点\n",
        f"训练组按图像 ID 的 SHA-256 首字节奇偶拆分，A、B 与正式验证图片互斥。原模型权重摘要为 `{lock['base_sha256']}`，本轮选参锁定文件摘要为 `{summary['selection_sha256']}`。模型权重和推理规则各自独立，分类头和骨干在此次编辑中冻结。本轮评分为同一课程数据上的观测结果。",
        "[完整评分](output/scores.csv) · [权重编辑锁定记录](output/selection.json) · [分割候选评分](output/seg_selection.json) · [检测候选评分](output/det10.json) · [诊断补丁](output/diagnostic_delta.pt) · [采用的补丁](output/accepted_delta.pt) · [运行日志](cloud.log)"])
    return "\n\n".join(parts)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    verify(args.directory,args.reference)
    dest=args.out or args.directory/"云端三任务权重编辑实验报告.md"
    dest.write_text(make_report(args.directory),encoding="utf-8")
    print(dest)
