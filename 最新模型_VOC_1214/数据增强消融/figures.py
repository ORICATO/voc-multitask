"""Plot measured data. Examples use the same transform functions as training."""
import env
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from audit import GROUPS,OUTPUTS,KEYS,LABELS,DIFFS,losses
from protocol import NAMES,save
from pathlib import Path
for f in ('msyh.ttc','msyhbd.ttc'):
    font_manager.fontManager.addfont('C:/Windows/Fonts/'+f)
INK='#152f47'
MUTED='#50677b'
COLORS=['#58738e','#00796d','#c45c21']
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c6d4df','xtick.color':MUTED,
    'ytick.color':MUTED,'text.color':INK,'font.size':11,'axes.labelcolor':MUTED,'axes.titlecolor':INK,
    'axes.titleweight':'bold','axes.titlepad':14,'xtick.major.size':0,'ytick.major.size':0})
def canvas(title,note,rows,cols,h=7):
    fig,axes=plt.subplots(rows,cols,figsize=(14,h),squeeze=False)
    fig.text(.055,.949,title,fontsize=19,weight='bold',va='top')
    fig.text(.055,.943-.42/h,note,fontsize=11,color=MUTED,va='top')
    fig.subplots_adjust(left=.065,right=.969,bottom=.115,top=.94-1.22/h,hspace=.48,wspace=.18)
    return fig,axes
def finish(fig,path):
    fig.savefig(path,dpi=152,facecolor='white')
    plt.close(fig)
def bars(info,out):
    fig,ax=canvas('三组增强方案的验证成绩','固定 315 张验证图   /   单尺度 576   /   分数单位为 %，三项均值不含 mAP75',2,1,9.3)
    for i,(key,title) in enumerate(OUTPUTS.items()):
        a=ax[i,0]
        a.set_title(title,loc='left')
        a.grid(axis='y',color='#e4edf1');a.set_axisbelow(True)
        a.set_ylim(0,108)
        for j,(g,name) in enumerate(GROUPS.items()):
            v=info['percent'][key][g]
            r=a.bar(np.arange(5)+(j-1)*.25,v,.232,color=COLORS[j],label=g+'  '+name)
            a.bar_label(r,fmt='%.2f',fontsize=9.6,padding=2)
        a.set_xticks(range(5),LABELS)
        if i==0:a.legend(loc='lower right',bbox_to_anchor=(1,1.015),frameon=False,ncol=3)
    finish(fig,out/'三组成绩.png')
def changes(info,out):
    fig,ax=canvas('增加数据增强后，各项得分改变了多少','横轴为差值（百分点）   /   点为实测差值，线段为 95% 配对 Bootstrap 区间，竖线表示没有变化',1,2,7.8)
    for a,(key,title) in zip(ax[0],OUTPUTS.items()):
        a.set_title(title,loc='left')
        a.axvline(0,color='#98acbb',lw=1)
        a.grid(axis='x',color='#e4edf1');a.set_axisbelow(True)
        for j,(g,h) in enumerate(DIFFS):
            y=np.arange(4)*4+j
            d=(np.array(info['percent'][key][g])-info['percent'][key][h])[[0,1,3,4]]
            bounds=np.array([info['interval_fraction'][key][g+h][k] for k in ('F1','AP50','mIoU','mean')])*100
            a.hlines(y,bounds[:,0],bounds[:,1],color=COLORS[j],lw=2)
            a.scatter(d,y,label=g+' − '+h,s=44,color=COLORS[j],zorder=3)
        a.set_yticks(np.arange(4)*4+1,['F1','AP50','mIoU','均值'])
        a.invert_yaxis()
        a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.05),frameon=False)
    finish(fig,out/'指标变化.png')
def curves(out):
    fig,axes=canvas('联合训练与区域精修的损失曲线','竖虚线标出主模型取用的第 30 轮。增强改变了训练样本的难度，模型表现以固定验证集为准。',2,2,9)
    for j,(g,name) in enumerate(GROUPS.items()):
        main=losses(g);reg=losses(g,True)
        values=[[r[k] for r in main] for k in ('total','kd','giou')]
        values.append([r['edge']+1.4*r['quality']+r['category']+.85*r['mask']+r['focal']+2*r['giou']+r['confidence'] for r in reg])
        for a,v in zip(axes.flat,values):
            a.plot(range(1,1+len(v)),v,color=COLORS[j],lw=2,label=g+'  '+name)
    for i,(a,k) in enumerate(zip(axes.flat,['联合训练总损失','特征蒸馏损失（未加权）','主检测头 GIoU 损失','区域精修与辅助检测总损失'])):
        a.set_title(k,loc='left');a.grid(axis='y',color='#e4edf1')
        a.set_xlabel('训练轮次')
        if i!=3:a.axvline(30,color='#8f9daa',ls='--',lw=1)
    axes[0,0].legend(frameon=False)
    finish(fig,out/'训练损失.png')
def examples(out):
    from protocol import read
    meta=read(out/'样例参数.json')
    samples=np.load(env.WORK/'examples.npz')
    fig,axes=canvas('同一张训练图在三组中的输入与标注','主图 '+meta['A']['main']+'   /   上排为反归一化的输入，下排显示同步变换的检测框与分割前景。C 组展示一次四图拼接。',2,3,10.6)
    fig.subplots_adjust(left=.045,right=.955,bottom=.04,top=.806,wspace=.04,hspace=.04)
    for j,(g,mode) in enumerate(env.MODES.items()):
        side=meta[g]['side']
        img=samples[g]
        for a in axes[:,j]:
            a.imshow(img);a.axis('off')
        axes[0,j].set_title(g+'   '+GROUPS[g]+'   /   '+str(side),color=COLORS[j])
        a=axes[1,j];mask=samples[g+'mask']
        a.imshow(np.ma.masked_where((mask==0)|(mask==255),mask),alpha=.52,cmap='tab20',vmin=1,vmax=20,interpolation='nearest')
        for box,cat in zip(meta[g]['boxes'],meta[g]['classes']):
            if cat<0:continue
            u,t,r,d=box
            a.add_patch(Rectangle((u,t),r-u,d-t,edgecolor='#ffe274',lw=1.6,fill=False))
            a.text(min(u,side*.77),max(0,t),NAMES[int(cat)],va='top',fontsize=9,color='white',bbox=dict(facecolor=INK,edgecolor='none',pad=2))
    finish(fig,out/'增强样例.png')
if __name__=='__main__':
    import sys
    from protocol import read
    out=env.BASE if env.WORK.name=='runs' else env.WORK
    examples(out)
    if '--examples' not in sys.argv:
        info=read(env.WORK/'summary.json')
        bars(info,out);changes(info,out);curves(out)
