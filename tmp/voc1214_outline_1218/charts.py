from paths_cv import *
os.environ['MPLCONFIGDIR']=str(temp/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker
import numpy as np
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
regular=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=font_manager.FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
navy='#102D40'
blue='#1857B5'
teal='#007C71'
red='#BE4B17'
gray='#4A6478'
muted='#CAD6DF'
gold='#C45D15'
violet='#6D44A1'
plt.rcParams.update({'font.family':regular.get_name(),'axes.unicode_minus':False,'font.size':13,'text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,'axes.facecolor':'white','figure.facecolor':'white','legend.frameon':False,'lines.linewidth':2.6})
def data(s):
    return np.array([[float(x) if x else np.nan for x in r.values()] for r in readcsv(tb/s)])
def chart(title,sub):
    f=plt.figure(figsize=(16,9),dpi=150)
    f.text(.042,.907,title,fontsize=26,fontproperties=bold)
    f.text(.043,.85,sub,fontsize=15,color=gray)
    f.add_artist(plt.Line2D([.043,.958],[.815,.815],lw=1.1,color=muted,transform=f.transFigure))
    return f
def note(f,s):
    f.add_artist(plt.Line2D([.043,.958],[.092,.092],lw=1.1,color=muted,transform=f.transFigure))
    f.text(.043,.039,s,fontsize=13,color=gray)
def axes(f,pos,xlim=(1,40),ticks=(1,10,20,30,40),sel=True):
    a=f.add_axes(pos)
    a.set_xlim(*xlim)
    a.set_xticks(ticks)
    a.grid(axis='y',color='#DCE6ED',linewidth=.9)
    a.tick_params(axis='both',length=0,pad=8,labelsize=12)
    a.yaxis.set_minor_locator(ticker.NullLocator())
    if sel:
        a.axvline(30,color=red,alpha=.8,linestyle=(0,(2,2)),lw=1.6)
    return a
def title(ax,s,tint=navy,pad=12):
    ax.set_title(s,fontproperties=bold,fontsize=16,color=tint,loc='left',pad=pad)
def spot(ax,x,y,label,offset=(8,8),c=red):
    ax.scatter([x],[y],s=95,color=c,edgecolor='white',lw=1.6,zorder=5,clip_on=False)
    ax.annotate(label,(x,y),color=c,xytext=offset,textcoords='offset points',fontproperties=bold,fontsize=14,annotation_clip=False,bbox=dict(facecolor='white',alpha=.95,edgecolor='none',pad=1))
def save(f,name):
    f.savefig(fig/(name+'.png'),dpi=155)
    plt.close(f)
lr=data('P05_全量训练逐轮学习率.csv')
f=chart('先联合训练，再固定基础模型做区域精修','第一阶段的第 30 轮 EMA 是第二阶段的起点。两阶段各自从第 1 轮开始计数，曲线记录每轮末的学习率。')
f.text(.045,.737,'阶段一   ·   共享骨干与三个基础任务头',fontsize=18,fontproperties=bold,color=blue)
f.text(.566,.737,'阶段二   ·   辅助检测与区域精修',fontsize=18,fontproperties=bold,color=teal)
f.add_artist(plt.Line2D([.527,.527],[.14,.755],color=muted,lw=1,transform=f.transFigure))
for j,(label,bot,scale,yl,yt,ylab) in enumerate([
    ('常规任务头学习率（× $10^{-4}$）',.488,1e4,8.6,[0,3,6],'6.5'),
    ('骨干最深层学习率（× $10^{-5}$）',.19,1e5,4.8,[0,2,4],'3.5')]):
    a=axes(f,[.071,bot,.42,.164])
    title(a,label)
    a.set_ylim(0,yl);a.set_yticks(yt)
    a.axvspan(1,3,color='#E2F0FB',zorder=0)
    a.axvspan(30,40,color='#F2F5F8',zorder=0)
    a.plot(lr[:,0],lr[:,2-j]*scale,color=blue)
    spot(a,3,lr[2,2-j]*scale,ylab,(10,8),blue)
    spot(a,30,lr[29,2-j]*scale,'第 30 轮',(-72,29))
a=axes(f,[.597,.35,.354,.302],(1,30),(1,5,10,15,20,25,30),False)
a.set_ylim(0,9.1);a.set_yticks([0,2,4,6,8])
title(a,'辅助 FCOS 与区域模块学习率（× $10^{-4}$）')
a.plot(lr[:30,0],lr[:30,3]*1.e4,color=teal)
spot(a,30,lr[29,3]*1e4,'第 30 轮 EMA',(-96,43),teal)
f.text(.567,.235,'固定共享骨干与三个基础任务头',fontsize=17,color=teal,fontproperties=bold)
f.text(.567,.174,'每批 6 张，30 轮共更新 6,300 次。',fontsize=15,color=gray)
note(f,'横轴为训练轮次。联合训练先预热 3 轮再余弦衰减，共运行 40 轮。灰色区域为选定第 30 轮之后的训练记录。')
save(f,'P05_两阶段学习率')
loss=data('P07_逐轮训练损失.csv')
ev=data('P07_内部三折验证指标.csv')
f=chart('第 30 轮后，训练损失继续下降，三项均值变化很小','训练集内部三个开发折等权平均   /   训练损失逐轮记录   /   基础三头每 5 轮评估一次   /   橙色虚线标出第 30 轮')
a=axes(f,[.08,.535,.382,.19])
a.set_ylim(0,10)
a.set_yticks([0,3,6,9])
title(a,'联合训练总损失')
a.plot(loss[:,0],loss[:,1],c=navy)
spot(a,30,loss[29,1],'1.084',(-58,18))
spot(a,40,loss[39,1],'0.916',(-20,17),gray)
a=axes(f,[.08,.177,.382,.193])
title(a,'各分支损失（加权前，对数轴）',pad=41)
a.set_yscale('log');a.set_ylim(.0001,12)
a.set_yticks([.0001,.001,.01,.1,1,10],['0.0001','0.001','0.01','0.1','1','10'])
a.yaxis.set_minor_locator(ticker.NullLocator())
for j,(k,c) in enumerate([('分类',blue),('检测',teal),('分割',violet),('蒸馏',gray)]):
    a.plot(loss[:,0],loss[:,j+2],label=k,color=c,ls='--' if j==3 else '-')
a.legend(loc='lower left',bbox_to_anchor=(0,.99),borderaxespad=0,ncols=4,columnspacing=1.55,fontsize=12,handlelength=1.55)
for j,(label,c,rng,ticks) in enumerate([
    ('多标签分类   Macro-F1（%）',blue,(93,96.2),[93,94,95,96]),
    ('目标检测   mAP50（%）',teal,(65,91),[65,75,85]),
    ('语义分割   mIoU（%）',violet,(83,88),[83,85,87])]):
    a=axes(f,[.566,.637-j*.23,.382,.102],(5,40),(5,10,15,20,25,30,35,40))
    a.set_ylim(*rng);a.set_yticks(ticks)
    title(a,label,pad=10)
    a.plot(ev[:,0],ev[:,j+1],c=c,marker='o',markersize=5)
    spot(a,30,ev[5,j+1],f'{ev[5,j+1]:.2f}%',(-25,-26 if j!=1 else -25))
note(f,'横轴为联合训练轮次。第 30 轮与第 40 轮的三项均值分别为 88.81% 和 88.78%。外层 315 张验证图未用于选轮。')
save(f,'P07_训练与选轮')
