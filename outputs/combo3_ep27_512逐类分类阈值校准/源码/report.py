"""Build the offline validation report, embedding the original JPEG bytes unchanged."""
import argparse
import base64
import csv
import json
from pathlib import Path
import numpy as np
from calibrate import ROOT, ZH

def table(name):
    with (ROOT/name).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def build(dataset,preview=None):
    summary=json.loads((ROOT/"verification.json").read_text(encoding="utf-8"))
    rows=summary["scores"]
    assert summary["identical_box_geometry_class_confidence_and_segmentation"]==315
    by_image={}
    for row in table("全部判定变化.csv"):
        by_image.setdefault(row["图像ID"],[]).append(row)
    with np.load(ROOT/"validation_inputs.npz") as data:
        ids=data["ids"].tolist()
        scores=data["scores"]
        labels=data["truth"]
    cuts=json.loads((ROOT/"calibration.json").read_text(encoding="utf-8"))["cuts"]
    assert cuts["A"]==cuts["B"]==[.55]*20
    assert len(by_image)==13 and len(ids)==len(set(ids))==315
    assert ids==(ROOT/"validation_ids.txt").read_text(encoding="utf-8-sig").split()
    blocks=[]
    for sid,flips in sorted(by_image.items(),key=lambda entry: (entry[1][0]["C_相对A"]=="退步",entry[0])):
        idx=ids.index(sid)
        photo=base64.b64encode((dataset/"trainval"/"trainval_images"/(sid+".jpg")).read_bytes()).decode()
        def names(mask):
            return "、".join(n for n,v in zip(ZH,mask) if v) or "无"
        tags=names(labels[idx]==1)
        good=any(f["C_相对A"]=="改进" for f in flips)
        group="good" if good else "bad"
        text="纠正" if good else "新增误报"
        subrows=""
        for v in flips:
            ground={"0":"困难","1":"有","-1":"无"}[v["真值"]]
            judge={"改进":"纠正","退步":"误报","忽略":"不计分"}[v["C_相对A"]]
            style="muted" if judge=="不计分" else group
            subrows+=f'<tr><td>{v["类别"]}</td><td>{ground}</td><td>{float(v["融合分数"]):.5f}</td>'
            for key in "ABC":
                subrows+=f'<td>{"有" if v[key+"_判定"]=="1" else "无"} · {float(v[key+"_阈值"]):.3f}</td>'
            subrows+=f'<td class="{style}">{judge}</td></tr>'
        blocks.append(f"""<article data-group="{group}"><img src="data:image/jpeg;base64,{photo}" alt="验证图 {sid}">
        <div><h3 class="{group}">{text}　<span>{sid}</span></h3>
        <p>有效正类　{tags}</p><p>A、B 预测　{names(scores[idx]>=cuts['A'])}　　C 预测　{names(scores[idx]>=cuts['C'])}</p>
        <div class="scroll"><table><thead><tr><th>变化类别</th><th>真值</th><th>融合分数</th><th>A · 阈值</th><th>B · 阈值</th><th>C · 阈值</th><th>结果</th></tr></thead>
        <tbody>{subrows}</tbody></table></div></div></article>""")
    title={"A":"A　共用参数 512","B":"B　五折筛选后固定","C":"C　全量校准","B_OOF":"B　回退前折外复核"}
    metrics=""
    for r in rows:
        key=r["方案"]
        metrics+=f'<tr><td>{title[key]}</td>'+''.join(f'<td>{r[q]:.5f}</td>' for q in ["Macro-F1","mAP50","mIoU","综合分"])+f'<td>{r["FP"]}</td><td>{r["FN"]}</td></tr>'
    choices=""
    for row in table("逐类阈值与指标.csv"):
        if row["C_阈值"]==row["A_阈值"]:
            continue
        choices+=f'<tr><td>{row["类别"]}</td><td>{row["有效正例"]}</td><td>0.550</td><td>{float(row["C_阈值"]):.3f}</td><td>{float(row["A_F1"]):.4f}</td><td>{float(row["C_F1"]):.4f}</td><td>{float(row["C_F1变化_百分点"]):+.2f}</td></tr>'
    content="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>第 27 轮 · 逐类分类阈值验证</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f8;color:#162f48;margin:0;font:16px/1.65 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;padding:24px;margin:auto}header{background:#112e46;color:white;padding:28px 32px;border-radius:14px}
small{font-size:14px;color:#8ce5cd;letter-spacing:1px}h1{font-size:30px;margin:6px 0}h2{font-size:22px;margin:26px 0 12px}
h3{margin:0 0 6px;font-size:19px}span{color:#53657c;font:16px Consolas,monospace}p{margin:4px 0}
section,article{background:white;border:1px solid #dfe7ed;border-radius:12px;padding:16px 21px;margin:12px 0;break-inside:avoid}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;font-size:15px;padding:8px 11px;border-bottom:1px solid #e4ebf0}
td:first-child,th:first-child{text-align:left}th{background:#ecf2f7;font-size:14px}tbody tr:last-child td{border-bottom:0}
thead,tr{break-inside:avoid}#overall tr:nth-child(3){background:#e2f6ef;color:#006654;font-weight:bold}
.good{color:#007361}.bad{color:#b43e21}.muted{color:#596d80}
article{display:grid;grid-template-columns:29% 1fr;gap:22px;align-items:center}article>div{min-width:0}img{width:100%;height:236px;object-fit:contain;background:#f2f5f8;border-radius:6px}
article table{margin-top:12px}article td,article th{padding:8px}button{border:none;background:#dfe8ef;border-radius:7px;cursor:pointer;font:inherit;color:#223a53;margin:0 6px 5px 0;padding:6px 16px}
button.on{color:white;background:#15476b}article[hidden]{display:none}
@media(max-width:900px){article{display:block}main{padding:12px}section,article,header{padding:14px}h1{font-size:23px}img{height:250px}}
@media print{body{background:white}header,small{color:#123}button{display:none}article[hidden]{display:grid}td,th,article td,article th{font-size:11px;padding:4px}main{padding:0}img{height:170px}}
</style><main><header><small>VOC　 /　 第 27 轮　 /　 512 × 512　 /　 315 张验证图</small>
<h1>逐类调整分类阈值，哪些判定变了？</h1>
<p>全量校准后，综合分从 0.87892 升到 0.88126。五折复核没有找到稳定获益的类别，稳健方案保留了原阈值。</p></header>
<h2>三组固定方案与折外复核</h2><section><div class="scroll"><table id="overall"><thead><tr><th>联合推理</th><th>分类 Macro-F1</th><th>检测 mAP50</th><th>分割 mIoU</th><th>综合分</th><th>误报</th><th>漏判</th></tr></thead><tbody>"""+metrics+"""</tbody></table></div>
<p class="muted">最后一行汇总每张图在留出折上的分类判定，供 B 组筛选阈值。C 组在同一批图上校准和计分，属于验证集自评。</p></section>
<h2>C 组的 6 项调整</h2><section><div class="scroll"><table><thead><tr><th>类别</th><th>正例数</th><th>A 与 B 阈值</th><th>C 阈值</th><th>A 类别 F1</th><th>C 类别 F1</th><th>变化（百分点）</th></tr></thead><tbody>"""+choices+"""</tbody></table></div>
<p class="muted">其余 14 类均为 0.550。逐图核验了分类融合分数、检测框坐标、类别、置信度和分割掩膜，三组完全一致。</p></section>
<h2>13 张原图的判定对照</h2>
<p>按图像级标签计，纠正 9 项，新增 5 项误报。另有 1 项困难标签的判定发生变化，评分忽略该项。</p>
<p class="muted">每个单元格列出是否判为该类及对应阈值。融合分数达到或超过阈值时判为有。</p>
<nav><button data-show="all" class="on">全部 13 张</button><button data-show="good">纠正 8 张</button><button data-show="bad">新增误报 5 张</button></nav>
"""+''.join(blocks)+"""<script>
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
document.querySelectorAll('button').forEach(a=>a.classList.toggle('on',a===b))
document.querySelectorAll('article').forEach(a=>a.hidden=b.dataset.show!=='all' && a.dataset.group!==b.dataset.show)
})
</script></main></html>"""
    (ROOT/"验证结果与原图对照.html").write_text(content,encoding="utf-8")
    if preview:
        # A compact report page for screenshot export with a headless browser.
        pair=[next(b for b in blocks if sid in b) for sid in ("2008_000107","2008_001610")]
        page=content.split("<h1>")[0]+"""<h1>同一张图，换阈值后判定如何变化？</h1>
        <p>融合分数保持不变。A 与 B 共用 0.550，C 使用逐类校准阈值。下表列出有变化的类别。</p></header>"""
        preview.write_text(page+''.join(pair)+"</main></html>",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    build(args.dataset,args.preview)
