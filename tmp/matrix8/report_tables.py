"""Render paired scores from audited image records (all metrics on the 0--100 scale)."""
import csv
from pathlib import Path

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def md(headers,rows):
    row=lambda args:'| '+' | '.join(str(x) for x in args)+' |'
    return '\n'.join([row(headers),row(['---']+['---:']*(len(headers)-1))]+[row(r) for r in rows])

keys=('macro_f1_100','mAP50_100','mIoU_100','mean_100')
def values(record): return [f'{float(record[k]):.4f}' for k in keys]

def core_tables(root):
    core=read_csv(root/'核心消融矩阵/matrix_128.csv'); ix={(r['split'],r['weight'],r['inference']):r for r in core}
    header=['权重与推理组合','分类 F1','检测 mAP50','分割 mIoU','全量综合','留出综合','小盆栽命中','盆栽误报'];rows=[]
    cases=[('原始第 21 轮','original','0000'),('仅盆栽权重编辑','plant','0000'),('仅分割背景偏置','seg','0000'),('仅三任务联合推理','original','1111'),('盆栽权重＋背景偏置','combined','0000'),('盆栽权重＋联合推理','plant','1111'),('背景偏置＋联合推理','seg','1111'),('三项全部开启','combined','1111')]
    for label,w,m in cases:
        a=ix['all',w,m]; h=ix['hold',w,m];rows.append([label,*values(a),values(h)[-1],a['small_plant_tp']+'/'+a['small_plant_n'],a['plant_fp']]);
    primary=md(header,rows)
    modes={'0000':'原生推理','1000':'只给盆栽启用检测辅助','0100':'只给其余 19 类启用检测框与掩膜辅助分类','0010':'只用掩膜调整检测框排序','0001':'只用整图分类和检测框辅助分割','1111':'四项推理规则同时启用'}; rows=[]
    for m,label in modes.items():
        a=ix['all','original',m];h=ix['hold','original',m];rows.append([label,*values(a),f"{float(a['mean_100'])-float(ix['all','original','0000']['mean_100']):+.4f}",values(h)[-1]])
    rules=md(['推理设置，固定原始权重','分类','检测','分割','全量综合','相对原生','留出综合'],rows)
    return primary,rules
