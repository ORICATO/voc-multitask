from pathlib import Path
import sys, csv, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.patches import Rectangle

p=Path(sys.argv[1]); inp=p/'含检测尺度的扩展消融/matrix_256.csv'
with inp.open(encoding='utf-8-sig',newline='') as f: rows=[r for r in csv.DictReader(f) if r['split']=='all']
assert len(rows)==256
font=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10})
wnames=['C5','盆栽偏置','背景偏置','检测尺度']; names=[];matrix=np.empty((16,16));bitstrings=[''.join(t) for t in itertools.product('01',repeat=4)]
for i,bs in enumerate(bitstrings):
    active='＋'.join(n for b,n in zip(bs,wnames) if b=='1');names.append(active or '原始第 21 轮')
    g={r['inference']:float(r['mean_100']) for r in rows if ''.join(r[x] for x in ('c5_weight','plant_bias','seg_bias','det_scale'))==bs};assert set(g)==set(bitstrings)
    matrix[i]=[g[k] for k in bitstrings]
fig,ax=plt.subplots(figsize=(13.4,8.4));fig.subplots_adjust(left=.245,right=.985,top=.858,bottom=.15)
cmap=colors.LinearSegmentedColormap.from_list('scores',['#f3f5f3','#d6eae4','#91d0bf','#46a899','#237e78','#155654'])
im=ax.imshow(matrix,cmap=cmap,aspect='auto',vmin=matrix.min(),vmax=matrix.max(),interpolation='nearest')
ax.set_xticks(np.arange(16));ax.set_xticklabels(bitstrings,fontsize=9);ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=6);ax.set_yticks(np.arange(16));ax.set_yticklabels(names,fontsize=9);ax.set_xticks(np.arange(-.5,16,1),minor=True);ax.set_yticks(np.arange(-.5,16,1),minor=True);ax.grid(which='minor',color='white',linewidth=.75);ax.tick_params(which='minor',length=0);[sp.set_visible(False) for sp in ax.spines.values()]
for (i,j),val in np.ndenumerate(matrix):
    rgb=cmap(im.norm(val));lum=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];ax.text(j,i,f'{val:.2f}',ha='center',va='center',fontsize=8.05,color='#102f2f' if lum>.55 else 'white')
for i,j in zip(*np.where(np.isclose(matrix,matrix.max(),rtol=0,atol=1e-10))):ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,edgecolor='#edaa35',linewidth=2,fill=False))
fig.text(.025,.955,'权重编辑与推理规则的 256 组消融',fontsize=19,weight='bold',color='#173d3a');fig.text(.026,.911,'315 张课程原图 · 三任务等权综合分（百分制）',fontsize=12,color='#365652')
fig.text(.025,.09,'行表示实际开启的权重编辑。列中四位依次表示盆栽检测辅助、其余类别辅助分类、检测框重排、分割融合。',fontsize=10,color='#294541');fig.text(.025,.052,'0 为关闭，1 为开启。边框标出按未舍入值计算的全表最高分，完整四位小数及各任务指标见 CSV。',fontsize=10,color='#294541');fig.savefig(p/'权重与推理组合热图.png',dpi=180,facecolor='white');plt.close(fig)
