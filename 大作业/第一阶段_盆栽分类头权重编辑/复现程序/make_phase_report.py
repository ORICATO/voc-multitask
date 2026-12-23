"""Generate the three-page Chinese project report from the five measured runs."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
from urllib.parse import quote
import xml.etree.ElementTree as ET

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageOps


GROUPS = "ABCDE"
NAMES = {"A": "原分类头", "B": "调整阈值", "C": "单行微调", "D": "均值差编辑", "E": "程序生成编辑"}
RULES = {"identity": "保留原权重", "threshold": "判定阈值", "logistic": "逻辑回归",
         "mean_difference": "均值差", "e1": "类均值中点", "e2": "收缩方差加权",
         "e3": "分位数投票", "e4": "难例加权与方向抑制"}
DEFAULT_DATA = Path(r"大作业/VOCdataset")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def install_styles(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
    s.footer_distance = Inches(.48)
    for name, font_cn, size, bold in (
        ("Normal", "宋体", 12, False), ("Title", "黑体", 18, True),
        ("Heading 1", "黑体", 15, True), ("Heading 2", "黑体", 12, True),
        ("表文", "宋体", 10.5, False), ("图注", "宋体", 10, False),
        ("资料链接", "宋体", 10, False)):
        st = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.font.name = "Times New Roman"
        st.font.size, st.font.bold, st.font.color.rgb = Pt(size), bold, RGBColor.from_string("202426")
        ff = st.element.get_or_add_rPr().get_or_add_rFonts()
        for k in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            ff.attrib.pop(qn("w:" + k), None)
        ff.set(qn("w:eastAsia"), font_cn)
        pf = st.paragraph_format
        pf.line_spacing = 1.12
        pf.space_before, pf.space_after = Pt(0), Pt(6)
        if name.startswith("Heading"):
            pf.space_before = Pt(5)
        if name == "表文":
            pf.space_before = pf.space_after = Pt(3)
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    foot = s.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    foot.add_run("第 ")
    f = OxmlElement("w:fldSimple"); f.set(qn("w:instr"), "PAGE"); foot._p.append(f)
    foot.add_run(" 页")


def table(doc, columns, rows, widths):
    t = doc.add_table(rows=0, cols=len(columns))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Inches(w)
    border = OxmlElement("w:tblBorders")
    for key in ("top", "bottom", "left", "right", "insideH", "insideV"):
        line = OxmlElement("w:" + key)
        for tag, val in (("val", "single"), ("sz", "4"), ("color", "CDD5D9")):
            line.set(qn("w:" + tag), val)
        border.append(line)
    t._tbl.tblPr.append(border)
    for index, row_data in enumerate([columns, *rows]):
        row = t.add_row()
        if index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for i, (cell, text, w) in enumerate(zip(row.cells, row_data, widths)):
            cell.width = Inches(w)
            p = cell.paragraphs[0]
            p.style = "表文"
            if i:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.add_run(str(text)).bold = index == 0
            if index == 0:
                sh = OxmlElement("w:shd"); sh.set(qn("w:fill"), "E8EEF0")
                cell._tc.get_or_add_tcPr().append(sh)


def links(doc, out, pairs):
    p = doc.add_paragraph(style="资料链接")
    for i, (label, target) in enumerate(pairs):
        if not target.exists():
            raise FileNotFoundError(target)
        if i:
            p.add_run("　")
        rel = quote(Path(os.path.relpath(target.resolve(), out.parent.resolve())).as_posix(), safe="/")
        rid = doc.part.relate_to(rel, RT.HYPERLINK, is_external=True)
        a = OxmlElement("w:hyperlink"); a.set(qn("r:id"), rid)
        r = OxmlElement("w:r"); pr = OxmlElement("w:rPr")
        col = OxmlElement("w:color"); col.set(qn("w:val"), "1B6473"); pr.append(col)
        un = OxmlElement("w:u"); un.set(qn("w:val"), "single"); pr.append(un)
        txt = OxmlElement("w:t"); txt.text = label
        r.append(pr); r.append(txt); a.append(r); p._p.append(a)


def heading(doc, label, page=False):
    p = doc.add_heading(label, level=1)
    p.paragraph_format.page_break_before = page


def description(row):
    key = row["rule"]; n = row["setting"]
    if key == "identity":
        return "保留原权重"
    if key == "threshold":
        return f"阈值 {n:g}"
    if key == "logistic":
        return f"正则强度 {n:.4g}"
    return f"{RULES.get(key, key)}，步长 {n:g}"


def best_label(group_stats, metric, group_names=GROUPS):
    best = max(group_stats[g][metric] for g in group_names)
    return "、".join(g for g in group_names if abs(group_stats[g][metric] - best) < 1e-10)


def choose_cases(rows):
    used = set()
    chosen = []
    def pick(label, condition):
        pool = [(r, g) for g in "ECDB" for r in rows if r["image_id"] not in used
                and int(r["label"]) != 0 and condition(r, g)]
        if not pool:
            return
        r, g = min(pool, key=lambda rg: (-abs(float(rg[0][rg[1]+"_prob"])-float(rg[0]["A_prob"])),
                                         "ECDB".index(rg[1]), rg[0]["image_id"]))
        used.add(r["image_id"]); chosen.append((label, r, g))
    pick("找回正例", lambda r,g: r["label"] == "1" and r["A_pred"] == "0" and r[g+"_pred"] == "1")
    pick("判定退化", lambda r,g: r[g+"_change"] == "退化")
    if len(chosen)<2:
        pick("纠正多报", lambda r,g: r["label"] == "-1" and r["A_pred"] == "1" and r[g+"_pred"] == "0")
    if len(chosen)<2:
        pick("判定相同，分数变化", lambda r,g: r["A_pred"] == r[g+"_pred"] and
             abs(float(r[g+"_prob"]) - float(r["A_prob"])) > 1e-6)
    while len(chosen)<2:
        n = len(chosen)
        pick("持续漏报", lambda r,g: r["label"] == "1" and all(r[k+"_pred"] == "0" for k in GROUPS))
        if len(chosen) == n:
            pick("判定一致", lambda r,g: all(r[k+"_pred"] == r["A_pred"] for k in GROUPS))
        if len(chosen) == n: break
    return chosen[:2]


def examples(doc, cases, data):
    canvas = Image.new("RGB",(1100,300),"white")
    for i, (_, r, _) in enumerate(cases):
        stem = r["image_id"]
        im = Image.open(data / "trainval/trainval_images" / (stem + ".jpg")).convert("RGB")
        xml = ET.parse(data / "trainval/trainval_annotations" / (stem + ".xml"))
        draw = ImageDraw.Draw(im)
        for obj in xml.findall("object"):
            if obj.findtext("name") != "pottedplant":
                continue
            bbox = obj.find("bndbox")
            bounds = [int(bbox.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
            draw.rectangle((bounds[0]-1,bounds[1]-1,bounds[2]-1,bounds[3]-1),
                           outline="#D82E21",width=3)
        pic = ImageOps.contain(im,(530,300),Image.Resampling.LANCZOS)
        x = i * 550 + (550 - pic.width)//2
        canvas.paste(pic,(x,(300-pic.height)//2))
    buf=io.BytesIO()
    canvas.save(buf,format="PNG"); buf.seek(0)
    p=doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_after=Pt(1)
    p.add_run().add_picture(buf,width=Inches(6.47))
    for position,(kind,row,g) in zip(("左图","右图"), cases):
        truth="有盆栽" if row["label"] == "1" else "无盆栽"
        p_a = float(row["A_prob"]); p_g = float(row[g+"_prob"])
        if kind == "持续漏报" and all(float(row[k+"_prob"]) == p_a for k in GROUPS):
            size = "小目标" if row["small"] == "1" else "目标框占图至少 5%"
            doc.add_paragraph(f"{position} {row['image_id']}（{size}）。原图标有盆栽，五组概率均为 "
                              f"{p_a:.4g}，均低于分类阈值。",style="图注")
            continue
        baseline_pred, edited_pred = ("阳性" if row[key+"_pred"] == "1" else "阴性" for key in ("A",g))
        doc.add_paragraph(f"{position} {row['image_id']}（标注{truth}，{kind}）。"
                          f"A 组概率 {p_a:.4g}，判为{baseline_pred}；"
                          f"{g} 组概率 {p_g:.4g}，判为{edited_pred}。", style="图注")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA)
    a = parser.parse_args()
    d, out = a.results, a.out
    measured = load_json(d/"metrics.json")
    lock, reg = load_json(d/"selection.json"), load_json(d/"regression.json")
    with (d/"per_image.csv").open(encoding="utf-8-sig",newline="") as src:
        rows=list(csv.DictReader(src))
    stats, choice = measured["groups"], lock["selection"]
    if measured["validation_images"] != len(rows) or len({r["image_id"] for r in rows}) != 315:
        raise ValueError("Incomplete per-image results")
    if not reg["pass"] or reg["images"]!=315:
        raise ValueError("Regression must pass before publishing the report")
    base=stats["A"]; ap0=base["ap"]; f10=base["f1"]
    identity=all(choice[g]["rule"]=="identity" for g in "CDE") and stats["B"]["threshold"]==.5
    ties={g:sum(c["valid_folds"]==5 and c.get("mean_ap")==1 and c.get("mean_f1")==1
                for c in lock["all_candidates"] if c["group"]==g and c["rule"]!="identity")
          for g in "CDE"}
    doc=Document(); install_styles(doc)
    doc.core_properties.title="盆栽分类头权重编辑实验"
    doc.core_properties.author=""
    doc.add_paragraph("盆栽分类头权重编辑实验",style="Title")
    p=doc.add_paragraph
    if identity:
        p(f"这次实验未找回新的盆栽。第 21 轮模型在原训练集内的五折上已达到 AP 和 F1 双满分，"
          f"预先规定的选参规则保留了原分类权重和 0.5 阈值。五组在 315 张验证图上的预测相同，"
          f"盆栽分类 AP 为 {ap0:.4f}，F1 为 {f10:.4f}，仍有 {base['fn']} 张正例漏报。")
    else:
        p(f"在第 21 轮 ConvNeXt V2-Base 多任务模型上，用同一套特征比较五种纠错方法。"
          f"最高验证 AP 为 {max(stats[g]['ap'] for g in GROUPS):.4f}（{best_label(stats,'ap')} 组），"
          f"最高 F1 为 {max(stats[g]['f1'] for g in GROUPS):.4f}（{best_label(stats,'f1')} 组）。")
    heading(doc,"一、验证集上的五组表现")
    p("复用原始模型的划分。315 张图中有 26 张盆栽正例、288 张负例和 1 张困难样本。"
      "困难样本不参加盆栽分类评分。AP 按分类分数排序计算，精确率、召回率和 F1 使用各组锁定的阈值。")
    table(doc,["组别与做法","AP","精确率","召回率","F1","20 类宏 F1"],
          [[g+"　"+NAMES[g]]+[f"{stats[g][k]:.4f}" for k in ("ap","precision","recall","f1","macro_f1")]
           for g in GROUPS],[1.68,.78,.9,.9,.78,1.46])
    heading(doc,"五折选中的参数")
    table(doc,["组别","最终选择","五折平均 AP","五折平均 F1"],
          [[g,description(choice[g]),f"{choice[g]['mean_ap']:.4f}",f"{choice[g]['mean_f1']:.4f}"]
           for g in GROUPS],[.6,2.7,1.6,1.6])
    if identity:
        p(f"每个编辑组比较了 8 个非零候选。C 组有 {ties['C']} 个、D 组有 {ties['D']} 个、"
          f"E 组有 {ties['E']} 个与原模型并列五折双满分。原模型的权重改变量为零，因此在同分时胜出。")
    p("五折样本均曾参与基线训练。315 张验证图用于本阶段锁定参数后的评价，也曾用于基线选轮及错误分析。")
    links(doc,out,[("五组结果明细",d/"summary.csv"),("五折候选分数",d/"fold_results.csv")])

    heading(doc,"二、小盆栽的召回与新增误报",page=True)
    small_n=int(base["small_positive_total"]); init_small=int(base["small_tp"])
    p(f"当一张正例图中最大的盆栽标注框仍不足整图面积的 5% 时，记作小目标正例。"
      f"本次验证集中共有 {small_n} 张，原模型找回 {init_small} 张。"
      "表中“找回”和“丢失”分别统计原模型漏报后被找回、原模型命中后被漏掉的正例。")
    table(doc,["组别","小目标命中","找回正例","丢失正例","新增误报","纠正误报"],
          [[g,f"{stats[g]['small_tp']} / {small_n}"]+[stats[g][k] for k in
             ("recovered_baseline_fn","lost_baseline_tp","new_fp","corrected_baseline_fp")]
             for g in GROUPS],[.55,1.35,1.15,1.15,1.15,1.15])
    if identity:
        p(f"在仍然漏报的 {base['fn']} 张正例中，有 {small_n-init_small} 张属于小目标。"
          "微调、固定编辑和程序生成三组实际部署的盆栽权重都与原模型相同，原先的误报也全部保留。")
    else:
        p("单行微调、固定公式编辑和生成程序的 AP 相对原模型分别变化 "
          + "、".join(f"{stats[g]['ap']-ap0:+.4f}" for g in "CDE")+"。")
    doc.add_heading("逐图查看判定或分数的变化",level=2)
    if identity:
        p("下图是两张持续漏报的原图，红框为盆栽标注。左图展示小目标，右图中最大的盆栽框占图至少 5%。"
          "两图展示不同尺寸的漏报。")
    else:
        p("下图使用课程原图，红框为人工标注的盆栽。优先展示找回的正例和由对变错的样本。")
    examples(doc,choose_cases(rows),a.data)
    links(doc,out,[("315 张图的概率与判定",d/"per_image.csv")])

    heading(doc,"三、实验实施与补丁核验",page=True)
    finals=lock["final_edit_set"]
    p("验证与训练均关闭随机翻转，通过分类线性层的前向输入钩子提取 1,024 维特征。"
      "只允许修改盆栽这一行权重与一个偏置。训练集共 1,258 张，55 张是盆栽正例，其中 15 张属于小目标。"
      "分层五折各含 3 张小目标正例，每一折只用本折拟合部分生成编辑。")
    p(f"纠错正例取小目标与盆栽漏报正例的并集。原训练集 55 张盆栽正例中有 {finals['missed_positives']} 张漏报，"
      f"最终用于拟合的 {len(finals['positives'])} 张纠错正例中，{finals['small_positives']} 张是小目标。"
      f"另取分数最高的 {len(finals['hard_negatives'])} 张真实负例。B 组按五折平均 F1 选阈值，"
      "C、D、E 按平均 AP 选参数，同分时再比较 F1 和权重改变量。")
    doc.add_heading("固定规则与生成程序如何比较",level=2)
    p("C 组拟合带原权重偏移惩罚的逻辑回归。D 组用正负例特征均值差确定方向，调整偏置使负例平均分近似保持。"
      "E 组由隔离上下文中的 Codex 在看到候选成绩前一次生成四个程序，分别采用类均值中点、收缩方差加权、"
      "分位数投票、难例加权与原方向抑制。每个程序试两个步长。运行前核对四份源码的 SHA-256。")
    invalid=sum(1 for c in lock["all_candidates"] if c.get("valid_folds",0)<5)
    if identity:
        p("现有选参样本无法区分原模型和多个非零候选在未见图片上的纠错能力。非零补丁未进入 315 张图的最终比较，"
          "本次结果不能判定它们的泛化效果，也不能据此推断池化特征已经丢失盆栽信息。"
          "要区分这两种解释，需要用基线未见过且确实发生过漏报的样本作独立选参。")
    else:
        p(f"未完成全部五折的候选有 {invalid} 个，完整训练集重拟合失败 {len(lock['refit_failures'])} 次。"
          f"E 组选中“{description(choice['E'])}”，验证 AP 相比 D 组变化 "
          f"{stats['E']['ap']-stats['D']['ap']:+.4f}，相比 C 组变化 {stats['E']['ap']-stats['C']['ap']:+.4f}。")
    doc.add_heading("回归检查与复现材料",level=2)
    err=max(x["max_target_probability_abs_error"] for x in reg["per_method"].values())
    p(f"把锁定的 C、D、E 补丁分别装回模型，在 315 张图逐张检查。实际盆栽概率与离线计算的最大绝对差为 "
      f"{err:.2g}。其余 19 类分数、检测框及其分数和类别、分割掩膜均与原模型逐项一致。"
      "复现实验可从下方的候选选择记录查到各折图像 ID、程序哈希和最终参数，补丁文件保存线性层相对于原权重的增量。")
    links(doc,out,[("选参及程序哈希",d/"selection.json"),("五组权重补丁",d/"patches.npz"),("逐图回归验收",d/"regression.json")])
    out.parent.mkdir(parents=True,exist_ok=True)
    doc.save(out)
    print(out)


if __name__=="__main__":
    main()
