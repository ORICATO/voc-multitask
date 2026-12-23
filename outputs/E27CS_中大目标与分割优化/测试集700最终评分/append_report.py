"""Make a separate offline report, preserving the original validation-only edition."""
import json,re
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent.parent/"模型优化.html"
h=src.read_text(encoding="utf-8")
scores=json.loads((here/"测试集成绩.json").read_text(encoding="utf-8"))["scores"]
p=scores['S+'];b=scores['S']
key='<script type="application/json" id="records-json">'
idx=h.index(key)+len(key)
payload,end=json.JSONDecoder().raw_decode(h[idx:])
assert not any(k=="E27C-S+" for k,_ in payload["tests"])
payload["tests"].append(["E27C-S+",p])
payload["testCompare"]=scores
h=h[:idx]+json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/')+h[idx+end:]
h=h.replace("S+ 未测 700 张",f'<a href="#final700">测试集 700 · {100*p["integer_mean"]:.3f} 分 ↓</a>')
h=h.replace("尚未评估","未列同口径记录")
h,n=re.subn(r'<div class="note warm"><b>最新 S\+ 暂无测试分。.*?</div>',
    f'<div class="note warm"><b>测试集本机复评</b>　S+ 导出整数框为 {100*p["integer_mean"]:.3f} 分，浮点框为 {100*p["mean"]:.3f} 分。89.027 是验证集整数框成绩。正式成绩以助教评测为准。</div>',h)
assert n==1
h=h.replace("测试部分仅归档既有成绩。","本页已补录 S+ 最新评分，其他版本沿用历史记录。")
def num(x):return f'{x*100:.3f}'
table=[]
for name,field in [('分类 Macro-F1','macro_f1'),('浮点框 mAP50','AP50'),('浮点框 mAP75','AP75'),('分割 mIoU','mIoU'),('浮点框综合分','mean'),('导出整数框 mAP50','integer_AP50'),('导出整数框综合分','integer_mean')]:
    style=' class="focus"' if field=='integer_mean' else ''
    delta=100*(p[field]-b[field])
    table.append(f'<tr{style}><td>{name}</td><td>{num(b[field])}</td><td>{num(p[field])}</td><td>{delta:+.3f}</td></tr>')
panel=f"""<section id="final700" style="break-before:page"><div class="sec-head"><h2><span>07</span>700 张测试集最终评分</h2><p>仅运行已锁定的 S+ 主方案 · 本机复评</p></div>
<div class="panel"><div class="blockhead"><h3>整数框综合分从 {num(b['integer_mean'])} 提高至 {num(p['integer_mean'])}</h3><span class="tag">共 1,805 个标注目标</span></div>
<div class="scroller"><table><thead><tr><th>计分项目</th><th>E27C-S</th><th>E27C-S+</th><th>变化（百分点）</th></tr></thead><tbody>{''.join(table)}</tbody></table></div>
<p class="small">按未取整数据计算差值。综合分为分类 Macro-F1、对应口径的检测 mAP50 与分割 mIoU 的算术平均。mAP75 单独报告。</p>
<div class="note">IoU 0.75 下，命中从 907 个增至 941 个。新增 40 个、丢失 6 个，净增的 34 个由 7 个中目标和 27 个大目标组成。IoU 0.50 下净增 1 个，小目标命中保持 76/193。</div>
<h3>展示分数对可见框的影响</h3>
<div class="scroller"><table><thead><tr><th>分数下限</th><th>S 命中</th><th>S+ 命中</th><th>S 误报</th><th>S+ 误报</th></tr></thead><tbody>"""
for q in ('05','10','25','50'):
    panel+=f'<tr><td>0.{q}</td><td>{b["tp"+q]}</td><td>{p["tp"+q]}</td><td>{b["fp"+q]}</td><td>{p["fp"+q]}</td></tr>'
panel+='''</tbody></table></div><p>仅当展示阈值为 0.50 时，上表中的误报数下降。展示阈值不改变完整评测的 mAP。</p>
<p class="small">使用已锁定的 E27C-Splus.pth。700 张测试图逐张经过一次共享骨干，先保存预测，后使用本机补充标注统一评分。与 S 的对比采用原先存档的预测文件。未使用本次成绩调参或改选候选。20 个分类文件、700 个检测 XML 与 700 个分割 PNG 均通过格式检查。来源为本目录的测试集成绩.json 与验证与测试成绩对照.csv。</p></div></section>'''
h=h.replace('<div class="footer">',panel+'<div class="footer">')
h=h.replace('导出成绩 CSV ↓','导出验证成绩 CSV ↓')
assert '暂无测试分' not in h and '未测 700' not in h and 'id="final700"' in h
dest=here/"模型优化（含S+测试成绩）.html"
dest.write_text(h,encoding="utf-8")
print(dest,dest.stat().st_size)
