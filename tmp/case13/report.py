import csv
import json
import re
from pathlib import Path
from archive import REF_LOC,EDIT_LOC,read_maps,xml_boxes
from pictures import *
from show_class import FILENAME as CLASS_FIG,PICKS as CLASS_PICKS
from show_det import FILENAME as DET_FIG
from show_seg import MAIN,SAME,bg_only,bg_iou

def load(n):
    return json.loads((WORK/n).read_bytes())

def ref(path):
    return Path(path).relative_to(ROOT).as_posix()

def img_link(id):
    return f"[{id}](<../VOCdataset/trainval/trainval_images/{id}.jpg>)"

def link(p,title):
    return f"[{title}](<{p}>)"

def mdtable(h,rs):
    return "\n".join(["| "+" | ".join(h)+" |","|"+"|".join(["---"]*len(h))+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rs]])

def make():
    cls=load("cls.json");det=load("det.json");ap=load("det_ap.json");seg=load("seg-scan.json");seg_rendered=load("seg.json")
    bg=bg_only(); sel={}
    for r in seg_rendered["cases"]:
        sel[(r["id"],r["cls"])]=r
    for r in seg["rows"]:
        r["iou_bg_joint"]=bg_iou(bg,r)
    drawings=sorted({k[0] for k in sel})
    ledger={"原权重出处":ref(REF_LOC),"最优权重出处":ref(EDIT_LOC),
            "记录口径":{"B":"第21轮原权重，原生推理","J":"第21轮原权重，完整联合推理","E":"第21轮，背景偏置减1、FCOS五层尺度修正、完整联合推理",
                  "分类标签":"1=有，-1=无，0=忽略。分类数组按VOC 20类顺序。检测与分割前景ID为1至20。","前景类别顺序":VOC,
                  "JSONL定位":"base_line 索引原权重目录 original_dev/hold.jsonl，best_line 索引最优目录 seg_dev/hold.jsonl。行号从1开始。"},
            "分类":cls,"检测_展示分数阈值050":det,"检测_课程完整候选集":ap,"分割_全体有标注的图类对":seg,
            "分割_分割头单项中间对照":ref(ROOT/"跨类别权重编程实验/分割头编辑/output"),
            "分割_本次重放":{"配置来源记录":seg_rendered["replay"],"重放图片":drawings,
                "原生与联合各阶段的混淆矩阵差异":{r["id"]:{k:v["confusion_difference"] for k,v in r["masks"].items()} for r in sel.values()},
                "像素掩膜目录":"模型分割掩膜","核验方式":"本机真前向。每图在排除255的像素上重算21×21混淆矩阵，与云端对应记录逐格比较。"}}
    (OUT/"逐图对照明细.json").write_text(json.dumps(ledger,ensure_ascii=False,indent=1),encoding="utf-8")
    split_name={"dev":"开发","hold":"留出"}
    # Human-readable full list of classification changes, including ignored labels and the additional joint-only hard case.
    with (OUT/"分类判定变化全表.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.writer(file);writer.writerow(["图像ID","划分","类别","真实标注","基线判有","原权重联合判有","最优判有","变化","基线整图概率","最优整图概率","最优最高同类框分","基线错误类数","联合错误类数","最优错误类数","基线JSONL行号","最优JSONL行号","原图相对项目路径"])
        for r in cls["rows"]:
            writer.writerow([r["id"],split_name[r["split"]],ZH[r["category"]],{1:"有",-1:"无",0:"忽略"}[r["truth"]],*["是" if r[k] else "否" for k in "BJE"],
                {"fixed":"补回漏报","regressed":"新增误报","ignored":"难例，忽略"}[r["kind"]],r["base_p"],r["best_p"],r["best_peak"]["score"],r["wrong_B"],r["wrong_J"],r["wrong_E"],r["base_line"],r["best_line"],ref(original_path(r["id"]))])
    bgtable=[]
    for pair in [("2010_001367","bicycle"),("2008_000400","bird"),("2008_000495","chair"),("2008_008362","chair"),("2009_001644","pottedplant"),("2009_001644","sofa")]:
        r=sel[pair];bgtable.append([img_link(r["id"]),split_name[r["split"]],ZH[r["cls"]],*[f"{v*100:.2f}%" for v in (r["base"]["iou"],r["joint"]["iou"],bg_iou(bg,r),r["best"]["iou"])]])
    det_table=[]
    for r in sorted(det["changes"],key=lambda r:r["direction"]!="improved"):
        det_table.append([img_link(r["id"]),split_name[r["split"]],ZH[r["cls"]],*[f"{r[k]['score']:.3f} / {r[k]['iou']:.3f}" for k in ("baseline","joint","best")],("补回" if r["direction"]=="improved" else "漏检")])
    lines=[
        "# 第 21 轮基线与最优配置的逐图正反例","",
        "在同一批 315 张课程原图上，整图分类有 31 张由错变为全对，4 张由全对变为有错。逐目标比较也有双向变化。一张留出图中的自行车少漏分 3,053 个像素，而另一张图中一个喂食器上有更多像素被误分成鸟。以下图片均来自课程数据集。","",
        "三组依次为第 21 轮原权重＋原生推理、同一原权重＋完整联合推理、分割背景偏置减 1＋FCOS 五层尺度修正＋完整联合推理。三组综合分依次为 82.8830、85.2261、85.4258。开发 157 张、留出 158 张，示例均标明划分。","",
        "## 一、分类：哪些图片从错到对，又有哪些从对到错","",
        f"![四张分类正反例](<{CLASS_FIG}>)","",
        mdtable(["划分","图片数","基线整图全对","最优整图全对","有错 → 全对","全对 → 有错"],[[lab,(m:=cls["modes"][key])["images"],m["exact_B"],m["exact_E"],m["wrong_to_right"],m["right_to_wrong"]] for key,lab in [("all","全量"),("hold","留出"),("dev","开发")]]),"",
        "整图全对要求该图所有可评分的类别都判对。VOC 标签 0 为难例，计算时忽略。按单个“图像－类别”统计，315 张中补回 47 个漏报，新增 9 个误报，另外 1 项变化发生在难例上。原权重启用联合推理就已产生所有有效分类翻转。","",
        "- "+img_link("2009_004095")+" 标注有狗和人。基线只报人，联合规则依据同类框与掩膜补回狗，整图全对。",
        "- "+img_link("2010_002701")+" 的牛在山坡上，整图概率只有 0.182。最高牛框分为 0.887，超过 0.75 的直接补判门槛。",
        "- "+img_link("2009_002519")+" 的有效阳性标注只有自行车。基线全对，启用联合规则后多报椅子。",
        "- "+img_link("2008_000107")+" 只标注椅子。基线只报椅子，最优配置同时报椅子和沙发。沙发整图概率为 0.079，检测和掩膜证据触发了补判。","",
        "[全部发生变化的分类记录](<分类判定变化全表.csv>)给出图片 ID、原图路径、真实标签、三组判定、分数和档案行号。","",
        "## 二、检测：定位修正可以补回真框，也会有高于阈值的框跌下去","",
        f"![固定阈值逐框对比](<{DET_FIG}>)","",
        "为便于解释单个实例，此表采用同一展示阈值：同类预测分 ≥0.50、框 IoU ≥0.50、按分数降序一对一匹配。IoU 为预测框与真实框的交并比。漏检时也画出对应候选，便于看清是定位还是分数导致漏检。","",
        mdtable(["原图","划分","标注实例","基线：分数 / IoU","原权重联合","最优","变化"],det_table),"",
        "315 张图共有 676 个真实框。上述展示阈值下，基线命中 480 个，原权重联合命中 475 个，最优命中 478 个。基线到最优新增 1 个命中、失去 3 个命中。椅子例中，分数保持 0.558，FCOS 修正框坐标使 IoU 越过 0.50。沙发例中，基线框的 IoU 已够，联合后置信度降到门槛以下。","",
        "课程 mAP50 使用原流程保留的全部候选框，按各类的完整置信度排序计算。用该口径复算，三组 mAP50 为 78.8400、80.0101、80.1464。单看能匹配的真值框分别有 614、614、609 个，因此这里的 mAP 提高不能解释成检出了更多目标。两张留出图展示了低分候选在课程口径下的双向变化："
        +img_link("2008_003691")+" 的汽车 IoU 由 0.488 升至 0.508，"+img_link("2009_003317")+" 的椅子由 0.516 降至 0.496。这两个候选在最优配置下的分数都低于 0.10。","",
        "## 三、分割：找回真实前景，也有把背景涂成物体的情况","",
        f"![自行车与鸟分割实图](<{MAIN}>)","",
        mdtable(["原图","划分","目标","基线 IoU","原权重联合","仅加背景编辑＋联合","最优 IoU"],bgtable),"",
        "- "+img_link("2010_001367")+" 的自行车有 11,714 个有效标注像素。基线命中 4,683 个，最优命中 7,736 个，漏掉的像素从 7,031 降到 3,978。固定联合推理，单独加背景偏置后已达到 65.61% IoU，这解释了这张图上权重编辑的主要贡献。",
        "- "+img_link("2008_000400")+" 的鸟有 1,982 个有效标注像素。基线与最优都正确分出 1,980 个，误标成鸟的像素却从 1,039 增至 2,188。图中喂食器上多出的青色区域可见，单独加入背景偏置时 IoU 已下降至 47.47%。",
        "- "+img_link("2008_008362")+" 是留出集中的退步例。最优配置找回全部 70 个基线漏掉的椅子像素，同时误标为椅子的像素由 754 增至 1,169，IoU 从 60.82% 降到 53.57%。","",
        "为展示变化方向，将单图单类 IoU ≥0.50 作为案例判据。全量有前景真值的 456 个图像－类别组合中，10 个由线下升至线上，2 个由线上跌至线下。留出集的 224 个组合中有 6 个向上跨线、0 个向下跨线。课程的整体分割指标 mIoU 仍按各类别的累计像素交并比计算。","",
        f"![同张留出图的不同类别对照](<{SAME}>)","",
        "同一张 "+img_link("2009_001644")+" 上，盆栽分割 IoU 从 46.83% 升至 65.96%，沙发从 88.22% 降至 81.00%。这张图在分类上还同时补回了瓶以外的两个漏报类别：盆栽和显示器。".replace("瓶以外的两个漏报类别：","两个漏报类别，"),"",
        "## 四、如何复核","",
        "1. 点击上表中的图片 ID 打开课程原图。原标注可在 "+link("../VOCdataset/trainval/trainval_classification","分类标签目录")+"、"+link("../VOCdataset/trainval/trainval_annotations","检测 XML 目录")+"、"+link("../VOCdataset/trainval/trainval_segmentations","人工分割掩膜目录")+"中按 ID 定位。分类无标注类别的误报以课程真值为准。","",
        "2. "+link("../"+ref(REF_LOC),"原权重云端逐图记录")+"保留原生与联合两种输出。"+link("../"+ref(EDIT_LOC),"含五层尺度修正的云端逐图记录")+"中的 seg_dev.jsonl、seg_hold.jsonl 对应最优物理参数，读取完整联合推理输出。表中的背景偏置单项来自"+link("../"+ref(ROOT/"跨类别权重编程实验/分割头编辑/output"),"独立分割头消融")+"。"+link("逐图对照明细.json","逐图对照明细")+"列出全部分类翻转、两个检测口径的匹配翻转、456 个分割图像－类别的数值及云端记录行号。","",
        "3. 分割图使用本机 GPU 从真实检查点和归档参数重放的预测。6 张原图、三种配置共 18 张掩膜；每张按课程原标注排除忽略像素（255），所得 21×21 混淆矩阵均与 Cloud Studio 对应记录逐格一致。云端归档保留的是逐图混淆矩阵，仅凭它无法验证每个像素的位置。"+link("模型分割掩膜","彩色索引 PNG 预测掩膜")+"保留原分辨率和类别 ID。",""]
    md=OUT/"基线与最优配置逐图证据.md"
    md.write_text("\n".join(lines),encoding="utf-8-sig")
    # Validate all Markdown destinations against the delivered directory and the course archives.
    for dest in re.findall(r"\]\(<([^>]+)>\)",md.read_text(encoding="utf-8-sig")):
        assert (OUT/dest).exists(),dest
    assert len(list((OUT/"模型分割掩膜").glob("*.png")))==18
    assert len(drawings)==6 and len(seg["rows"])==456
    print(md)

if __name__=="__main__":make()
