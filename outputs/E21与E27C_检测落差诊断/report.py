"""Render the verified results without labels or external resources."""
import json,csv
from pathlib import Path
here=Path(__file__).parent
d=json.loads((here/"诊断汇总.json").read_text(encoding="utf-8"))
with (here/"20类AP50对照.csv").open(encoding="utf-8-sig") as src:
    data=list(csv.DictReader(src))
def table(head,body):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in body)+'</tbody></table></div>'
def pct(x):
    return f'{x:.2f}%'
def mark(x):
    return f'{x:.2f}'
models=table('固定方案|验证 mAP50|测试 mAP50|下降（百分点）',[[n,mark(a),mark(b),mark(g)] for n,a,b,g in d['models']])
sets=table('划分|图片|目标|平均每图|小目标占比|密集图中的目标占比',[[name,n,t,mark(a),f'{s} / {t}　{pct(sp)}',f'{b} / {t}　{pct(bp)}'] for name,n,t,a,s,sp,b,bp,yr in d['datasets']])
recall=table('目标分组|验证命中 / 真值|验证召回|测试命中 / 真值|测试召回|下降（百分点）',[[n,f'{h} / {v}',pct(a),f'{k} / {t}',pct(b),mark(g)] for n,v,h,a,t,k,b,g in d['recall']])
trace=table('漏检时最后观察到的情况|全部漏检|其中小目标|其中来自密集图',d["validation_only"]["misses"]+[["合计",67,21,46]])
groups=table('只看验证集|图像数|组间共同类别数|共同类别 mAP50',[[n,m,q,mark(v)] for n,m,q,v in d["validation_only"]["groups"]])
gaprows=[]
for r in data:
    name,key,count,a,b,g,h=r.values()
    a,b,g,h=map(float,(a,b,g,h))
    gaprows.append([name,count,mark(a),mark(b),f'<span class="meter"><i style="width:{g*3.3:.2f}%"></i></span> {g:.2f}',f'{h:.3f}'])
classes=table('类别|验证目标数|验证 AP50|测试 AP50|AP50 下降（百分点）|对均值落差的贡献',gaprows)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>E21 与 E27-C 检测落差诊断</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#16304a;font:16px/1.76 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1080px,96%);margin:24px auto}header,section{border-radius:14px;padding:24px 32px;margin:15px 0}
header{background:#102e48;color:#fff}header div{font-size:14px;color:#8be3d3;letter-spacing:1px}
h1{font-size:29px;line-height:1.55;margin:9px 0}section{background:white;border:1px solid #dfe6ef}p{margin:8px 0 11px}h2{font-size:21px;margin:0 0 12px}
h2 span{color:#008478;margin-right:12px}a{color:#126394;text-decoration:none}nav{display:flex;flex-wrap:wrap;gap:8px 26px;padding:0 14px}
table{width:100%;border-collapse:collapse;font-size:15px;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e4ecf1;padding:8px 13px}th{background:#eef4f7;font-size:14px}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto;margin:12px 0}tr:hover{background:#f0faf8}tr:hover td{color:#005d54}
#gap tbody tr:last-child,#sets tbody tr:last-child,#recall tbody tr:first-child,#trace tbody tr:last-child{background:#e5f6f1;color:#006552;font-weight:bold}
.note{font-size:14px;color:#50657b}strong{color:#006d63}header strong{color:#8be3d3}
.meter{display:inline-block;width:140px;background:#f1f3f7;height:10px;margin-right:10px;text-align:left;vertical-align:middle}.meter i{height:100%;background:#c66c42;display:block}
#classes:not(.all) tbody tr:nth-child(n+6){display:none}
button{color:#13635b;background:#e1f3ee;padding:6px 14px;border:0;border-radius:6px;font:inherit;cursor:pointer}
aside{padding:10px 15px;background:#f3f7fb;border-left:3px solid #447da4;margin-top:12px}
@media(max-width:680px){section,header{padding:16px}h1{font-size:23px}h2{font-size:19px}main{margin:10px auto}td,th{padding:7px}.meter{width:54px}}
@media print{body{background:white}main{width:100%}header,header div{color:#123;background:white}nav,button{display:none}section{border:0;padding:10px 0}h2{break-after:avoid}tr{break-inside:avoid}td,th{font-size:12px;padding:5px}.scroll{overflow:visible}#classes:not(.all) tbody tr:nth-child(n+6){display:table-row}}
</style>
<main><header><div>VOC 目标检测　 /　 315 张验证图　 /　 700 张测试图　 /　 浮点框</div>
<h1>为什么 E21 和 E27-C 的检测分数都跌了约 10 分？</h1>
<p>两个模型在原生推理阶段就出现了相似落差。测试集的小目标占比是验证集的 2.19 倍，来自密集图的目标占比也更高。</p></header>
<nav><a href="#gap">模型对照</a><a href="#sets">样本分布</a><a href="#recall">召回率</a><a href="#trace">验证集漏检</a><a href="#classes">20 类对照</a><a href="#limits">结论边界</a></nav>
<section id="gap"><h2><span>01</span>大部分落差在联合推理前已经出现</h2>"""+models+"""
<p>E27 从原生到联合推理，验证集提高 4.07 个百分点，测试集提高 2.68 个百分点。两边的收益相差 1.39 个百分点。C 最后校准的图像分类阈值不改变检测输出。</p>
<p class="note">mAP50 为 20 类 AP 的等权平均，按百分制展示。切换为导出整数框、优先匹配未匹配真值后，C 从 83.64 降到 71.92，仍相差 11.72 个百分点。浮点框 mAP75 也从 55.63 降至 44.11。单纯的框取整或匹配口径差异无法解释主要落差。</p></section>
<section id="sets"><h2><span>02</span>训练与验证的目标构成更接近</h2>"""+sets+"""
<p class="note">小目标指等比缩放到 512 画布后框面积小于 1,024 像素²。密集图指至少标有 4 个目标的图片，未要求框之间互相重叠。两列占比均按目标数计算，同一目标可能同时满足两个条件。</p>
<p>训练、验证从 2008 至 2010 编号的 1,573 张图中划分，测试图中 310 张编号以 2010 开头，390 张以 2011 开头。两批清单没有相同 ID。编号前缀是来源差异的线索，无法单独证明哪种因素导致落差。</p></section>
<section id="recall"><h2><span>03</span>E27-C 在哪些场景漏得更多？</h2>"""+recall+"""
<p>测试集共 330 个未匹配目标，其中 253 个在密集图中，138 个是小目标。两者存在重叠。即便只看其余尺寸，召回率也下降了 4.76 个百分点。</p>
<aside><strong>只改变小目标占比会怎样？</strong>　假设两种尺寸的召回率保持验证集水平，将小目标占比由 4.88% 换成 10.69%，总体召回率从 90.09% 降至 86.81%，实际为 81.72%。因此小目标增多只能解释部分召回落差。这个计算不能直接分摊 mAP 的下降。</aside>
<p class="note">按全部输出框计算，不加 0.5 展示阈值。召回率按全部真值计数，mAP50 还受类别权重、误报排序与定位影响。</p></section>
<section id="trace"><h2><span>04</span>只在验证集追踪 67 个漏检</h2>"""+trace+"""
<p>对 315 张验证图以固定权重和 C 检测参数重新推理，检测摘要与历史记录逐张相符。按同类框与真值 IoU ≥ 0.50 检查各步骤。原始定位不足表示所有有效原始候选框都无法达到 IoU 要求，暂不要求类别分数。匹配竞争指存在达标同类框，但一对一评分时未获得匹配。</p>
<p><strong>21 个漏检的小目标中，16 个在最初就缺少位置足够准的框。</strong> 另有一部分目标在 NMS 或每图 100 框截断时失去候选。这个阶段记录不能保证单独改动该参数就能挽回相应数量的目标。</p>
<p>用验证真值识别重复误报，即与同类真值 IoU 达标却因该真值已匹配而计为误报的预测框。共 417 个，其中分数达到 0.50 的有 1 个。仅作影响估计，若准确移除这 417 个框、其余框和排序保持不变，验证 mAP50 从 83.56 到 84.05。实际推理没有真值可用，此数值不作为模型成绩。</p>
<h3>验证集内部对照</h3>"""+groups+"""
<p class="note">每对比较仅对两组都出现的类别求平均。小样本类别波动较大，不宜将组间差直接归因于编号年份或目标数量。两组分析均未使用测试标注。</p></section>
<section id="classes"><h2><span>05</span>E27-C 的 20 个类别 AP50 均有下降</h2>
<p>降幅最大的 5 类合计贡献 5.20 个百分点，约占总落差的 43.5%。验证集每类仅有 11 至 129 个目标，部分高分可能受到样本规模影响。</p>"""+classes+"""
<button id="toggle" aria-expanded="false">展开全部 20 类</button>
<p class="note">各类对均值落差的贡献为该类 AP50 降幅除以 20，以百分点计。这是算术分解，不能当作原因占比。</p></section>
<section id="limits"><h2><span>06</span>结论边界与复核依据</h2>
<p>现有证据指向训练和验证覆盖的困难场景不足，以及模型对小目标和密集场景的局限。验证集反复用于选轮、选规则，也可能带来乐观偏差。以上资料无法严格拆分各因素对 mAP 的因果贡献，也无法证明测试集的具体漏检阶段和验证集相同。</p>
<p>本次只重跑 315 张验证图。测试部分只核对已有预测文件、图片 ID 和已保存的最终聚合成绩，未打开测试标注包，未重新选模或调参。700 个 C 检测 XML 与先前共用参数 512 方案逐文件相同，核对了原有分类别 AP50 均值和总分。测试成绩为本机复评，历史上该测试集曾被多次评估。</p>
<p class="note"><a href="20类AP50对照.csv">20 类原始数值</a>　<a href="验证集目标追踪.csv">676 个验证目标追踪表</a>　<a href="诊断汇总.json">诊断汇总</a>　<a href="../combo3_ep27_验证集优化/finalist_validation.csv">历史验证汇总</a>　<a href="../combo3_ep27_验证集优化/test_selected.csv">历史测试汇总</a></p></section>
</main><script>
document.getElementById("toggle").onclick=function(){
const show=document.getElementById("classes").classList.toggle("all")
this.textContent=show?"只看降幅最大的 5 类":"展开全部 20 类"
this.setAttribute("aria-expanded",String(show))
}
</script></html>"""
(here/"检测落差分析.html").write_text(html,encoding="utf-8")
