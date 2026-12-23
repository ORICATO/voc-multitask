"""Build the offline Chinese validation report from the actual locked artifacts."""
import csv
import html
import json
import zipfile
from pathlib import Path
from urllib.parse import quote

from evaluation import METRICS, OUT, ROOT, save_csv


def table_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as src:
        return list(csv.DictReader(src))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


PREVIOUS = ROOT / "outputs" / "combo3_ep27_NMS050"
NAMES = {"hard050":"当前基线 512","all_576":"逐类校准 576","all_544":"逐类校准 544",
         "all_608":"逐类校准 608","shared_512":"共用参数 512"}
class_zh = "背景 飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()


def link(label, relative):
    return f'<a href="{quote(relative)}">{html.escape(label)}</a>'


def make_table(headers, records):
    return ('<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{k}</th>' for k in headers)
            + '</tr></thead><tbody>' + ''.join('<tr>'+''.join(f'<td>{val}</td>' for val in row)+'</tr>' for row in records)
            + '</tbody></table></div>')


def combined():
    v=table_rows(OUT/"finalist_validation.csv")
    t=table_rows(OUT/"test_selected.csv")
    baseline=load_json(PREVIOUS/"metrics.json")
    baseline_xml=load_json(OUT/"archived_baseline_xml.json")
    test_ref=load_json(ROOT/"outputs/combo3_ep27_重复框复评/summary.json")["test"]
    for mode in ("native","joint"):
        row=next(r for r in test_ref if r["recipe"]=="hard050" and r["mode"]==mode)
        t.append({"recipe":"hard050","mode":mode,"group":"all",**baseline["test"][mode],
                  "export_mean":baseline_xml["export_mean"] if mode=="joint" else None,
                  "small_hits":row["small_matched"],"small_gt":row["small_targets"],
                  "dense_hits":row["dense_matched"],"dense_gt":row["dense_targets"]})
    rows=[]
    for data,split in ((v,"315 验证"), (t,"700 本机复评")):
        refs={m:float(next(r["mean"] for r in data if r["group"]=="all" and r["recipe"]=="hard050" and r["mode"]==m))
              for m in ("native","joint")}
        for r in data:
            if r["group"]!="all" or r["recipe"] not in NAMES:
                continue
            row={"数据集":split,"方案":NAMES[r["recipe"]],"配置ID":r["recipe"],
                 "模式":"联合" if r["mode"]=="joint" else "原生"}
            row.update({key:float(r[key]) for key in METRICS})
            row["相对同模式基线变化_百分点"]=(row["mean"]-refs[r["mode"]])*100
            row["小目标匹配数"]=int(r["small_hits"])
            row["小目标总数"]=int(r["small_gt"])
            row["密集图匹配数"]=int(r["dense_hits"])
            row["密集图目标数"]=int(r["dense_gt"])
            row["导出整数框综合分"]=float(r["export_mean"]) if r.get("export_mean") else ""
            rows.append(row)
    return rows


def rank_table(rows,split,mode):
    group=[r for r in rows if r["数据集"]==split and r["模式"]==mode]
    best={k:max(r[k] for r in group) for k in METRICS}
    records=[]
    for name in NAMES:
        r=next(r for r in group if r["配置ID"]==name)
        cells=[r["方案"]]
        for k in METRICS:
            number=f'{r[k]:.5f}'
            cells.append(f'<strong>{number}</strong>' if r[k]==best[k] else number)
        cells.extend([f'{r["相对同模式基线变化_百分点"]:+.3f}' if name!="hard050" else "—",
                      f'{r["小目标匹配数"]}/{r["小目标总数"]}',f'{r["密集图匹配数"]}/{r["密集图目标数"]}'])
        records.append(cells)
    return make_table(["方案","分类 F1","检测 AP50","分割 mIoU","综合分","变化（点）","小目标","密集图"],records)


def main():
    scores=combined()
    save_csv(OUT/"入选方案双测总表.csv",scores)
    locked=load_json(OUT/"selected.json")
    table=[]
    for name in locked["plans"]:
        out=OUT/"入选结果"/name
        summary=load_json(out/"verified.json")
        with zipfile.ZipFile(out/"predictions.zip") as archive:
            assert len(archive.namelist())==1420 and archive.testzip() is None
        table.append([NAMES[name], " / ".join(locked["reasons"][name]),
                      f'{summary["inference_seconds_including_io"]:.1f} 秒',
                      link("联合预测 ZIP",f"入选结果/{name}/predictions.zip"),
                      link("逐类成绩",f"入选结果/{name}/per_class.csv")])
    downloads=make_table(["方案","入选依据","700 张推理耗时","导出预测","任务明细"],table)
    intersections=[]
    for name in NAMES:
        chosen=[r for r in scores if r["配置ID"]==name and r["模式"]=="联合"]
        intersections.append([NAMES[name],*[f'{r["导出整数框综合分"]:.5f}' for r in chosen]])
    integer=make_table(["方案","315 张整数框综合分","700 张整数框综合分"],intersections)
    by_class=[r for r in table_rows(OUT/"finalist_per_class.csv") if r.get("group","all")=="all" and r["mode"]=="joint"]
    cls_tables=[]
    for name in list(NAMES)[1:]:
        base=[r for r in by_class if r["recipe"]=="hard050"]
        chosen=[r for r in by_class if r["recipe"]==name]
        records=[]
        from evaluation import NAMES as english_names
        class_labels=dict(zip(["background"]+english_names,class_zh,strict=True))
        for a,b in zip(base,chosen,strict=True):
            assert a["class"]==b["class"]
            values=[class_labels[a["class"]]]
            for key in ("F1","AP50","IoU"):
                if b[key]:
                    vals=(float(a[key]),float(b[key]))
                    values.extend([f"{vals[1]:.4f}",f"{(vals[1]-vals[0])*100:+.2f}"])
                else:
                    values.extend(["—","—"])
            records.append(values)
        cls_tables.append(f'<details><summary>{NAMES[name]} 的逐类变化</summary>'+
                          make_table(["类别","F1","变化（点）","AP50","变化（点）","IoU","变化（点）"],records)+'</details>')

    style = """*{box-sizing:border-box}body{margin:0;color:#18324a;background:#edf2f5;font:16px/1.65 'Microsoft YaHei',sans-serif}
    main{max-width:1180px;margin:auto;padding:35px 28px 65px}header{padding:10px 0 16px}
    h1{font-size:clamp(25px,4vw,36px);line-height:1.35;margin:0 0 14px;letter-spacing:-.4px}h2{font-size:21px;margin:2px 0 10px}
    p{margin:8px 0 15px}header p{max-width:960px}strong{color:#006452;font-weight:700}
    section,details{padding:20px 24px;background:white;border-radius:12px;margin:16px 0;border:1px solid #d6e0e8}
    details details,section details{padding:12px 0;border:none;border-top:1px solid #deebef;border-radius:0;margin:6px 0}
    summary{cursor:pointer;font-weight:600}a{color:#0a557e;text-decoration:underline;text-underline-offset:3px}
    .scroll{overflow:auto}table{width:100%;border-spacing:0;font:15px/1.5 'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
    td,th{padding:10px 11px;text-align:right;white-space:nowrap;border-bottom:1px solid #e1e9ed}
    th{background:#e8f0f3;color:#304e63;font-size:14px}th:first-child,td:first-child{text-align:left}
    .note{font-size:14px;color:#425d70;margin:12px 0 0}article{display:flex;gap:15px;flex-wrap:wrap}
    @media(max-width:650px){main{padding:16px 10px}section,details{padding:14px 12px}}"""
    page=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>第27轮多任务模型 · 验证与复评</title><style>{style}</style></head>
    <body><main><header><h1>第 27 轮多任务模型的验证与复评</h1>
    <p>联合综合分为分类 Macro-F1、检测 mAP@0.5 和分割 mIoU 的算术平均。576 方案在 315 张上达到 <strong>0.89171</strong>，比当前 512 基线高 2.76 个百分点。预先入选的四套方案中，544 在 700 张补充标注上取得最高观测分 <strong>0.81642</strong>。</p>
    <article>{link("双测总表 CSV","入选方案双测总表.csv")}{link("源码与配置 ZIP","推理源码与入选配置.zip")}{link("使用说明","使用说明.txt")}{link("入选记录","selected.json")}</article></header>
    <section><h2>315 张验证集 · 联合推理</h2>{rank_table(scores,"315 验证","联合")}
    <p class="note">每组只跑一次共享骨干。原 1,258 张训练图用于训练和拟合候选框质量，315 张用于筛选尺度与校准参数。逐类方案在完整验证集上调过阈值及分割偏置，分数含选模收益。157/158 子组用于检查波动，均在这 315 张内。</p>
    <details><summary>查看原生推理</summary>{rank_table(scores,"315 验证","原生")}</details></section>
    <section><h2>700 张测试图 · 锁定后本机复评</h2>{rank_table(scores,"700 本机复评","联合")}
    <p class="note">本轮仅四套入选方案推理 700 张。基线引用上一轮已验证的 NMS 0.50 结果。复评真值来自用户提供的 VOC2012 补充标注，课程成绩由助教评测。</p>
    <details><summary>查看原生推理</summary>{rank_table(scores,"700 本机复评","原生")}</details></section>
    <section><h2>怎么理解这些改动</h2>
    <p>分类结合整图分数、C5 局部响应、检测证据及分割区域。检测用邻近框投票、掩膜支持、候选质量评分和按类去重改善排序。分割依据图像与候选框的类别置信度压低缺乏支持的前景类，并校准前景与背景的相对分数。</p>
    <p>逐类方案按类别固定规则。512 共用参数方案使用同一个类别判定阈值、一种检测策略和全局分割参数，省去两个树模型。每次推理只需所选配置对应的单一输入尺度。</p>
    <p class="note">小目标指按原图等比折算到 512 尺度后面积小于 32² 像素的真框。密集图指真框数至少 4 个的图像。表内两列给出全部输出框在同类 IoU≥0.50 一对一匹配下的命中数与目标总数。</p></section>
    <section><h2>入选预测与复现</h2>{downloads}
    <p class="note">每包 20 个分类 TXT、700 个检测 XML、700 个原图尺寸分割 PNG，均通过课程自查和回读核对。上表为本机 RTX 4070 Ti SUPER、FP32、batch 4 的单次推理实测，含图片读取及后处理，不计评分和压缩耗时。</p></section>
    <section><h2>315 张逐类差异</h2>{''.join(cls_tables)}</section>
    <section><h2>整数框与两种计分口径</h2>{integer}
    <p class="note">主表沿用历史浮点坐标和原评测器，先选同类最大 IoU 再判断是否重复。上表按提交坐标取整，并在尚未匹配的同类真框里寻找最大 IoU。700 张的整数框成绩已从导出的文件回读核对。</p>
    <p class="note">配对重采样以图像为单位，每组 1,000 次。验证集使用主表口径，700 张使用导出文件和原评测器。区间反映给定配置下的样本波动，未计入验证选模、训练随机种子等不确定性。</p>
    <article>{link("315 配对区间","validation_paired.csv")}{link("700 配对区间","test_paired_xml.csv")}{link("候选结果","finalist_validation.csv")}</article></section>
    </main></body></html>"""
    (OUT/"实验结果.html").write_text(page,encoding="utf-8")
    print("Final table rows",len(scores),"and offline comparison page generated.")


if __name__=="__main__":
    main()
