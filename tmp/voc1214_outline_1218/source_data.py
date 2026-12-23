from paths_cv import *
import shutil
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
os.environ['VOC_DATA']=str(d)
sys.path.insert(0,str(m/'src'))
from protocol import NAMES, outer,annotation
from metrics import match
def dump(path,rows):
    with (tb/path).open('w',encoding='utf-8-sig',newline='') as fd:
        csv.writer(fd).writerows(rows)
def copy(source,output):
    shutil.copyfile(source,output)
g=base/'模型结构图'
s=g/'答辩精简版/高清结构图'
e=base/'验证集逐图对比'
for src,dst in [
(s/'01_整体架构.png','P02_三项输出.png'),
(g/'01_整体模型结构图.png','P02_前向结构详图.png'),
(s/'03_三任务协同.png','P03_三任务协同.png'),
(g/'分层详图/03_双检测头.png','P03_双检测头详图.png'),
(s/'04_特征蒸馏.png','P04_检测特征蒸馏.png'),
(g/'分层详图/05_训练与检测特征蒸馏.png','P05_两阶段训练详图.png'),
(base/'数据增强消融/增强样例.png','P06_同步增强.png'),
(e/'答辩用图/11_同模型对照_2008_003003.png','P09_电视与盆栽.png'),
(e/'答辩代表案例/03_目标检测_2008_005214.png','P10_十盆植物.png'),
(e/'答辩代表案例/06_目标检测_2010_003127.png','P10_六架飞机.png'),
(d/'trainval/trainval_images/2010_003127.jpg','2010_003127.jpg')]:
    copy(src,fig/dst)
copy(root/'outputs/VOC_1214_蒸馏对照复核/蒸馏复评与配对区间.csv',tb/'P04_内部三折蒸馏对照.csv')
copy(base/'汇报数据/数据增强消融.csv',tb/'P06_增强对照.csv')
copy(base/'数据增强消融/配对区间.csv',tb/'P06_增强配对区间.csv')
rows=readcsv(m/'experiments/checkpoint_scores.csv')
dev=['D0','D1','D2']
loss=[readcsv(m/'experiments/training'/f/'loss.csv') for f in dev]
full=readcsv(m/'experiments/training/Full/loss.csv')
lr2=readcsv(m/'experiments/training/Full/regions/loss.csv')
assert len(full)==40 and len(lr2)==30
lr=[['轮次','联合训练骨干最深层学习率','联合训练常规任务头学习率','区域精修阶段学习率（单独计轮）']]
sl=[['轮次','开发三折训练总损失均值','三折分类损失均值（加权前）','三折检测损失均值（加权前）','三折分割损失均值（加权前）','三折蒸馏损失均值（加权前）','全量训练总损失']]
ev=[['轮次','分类 Macro-F1（%）','检测 mAP50（%）','分割 mIoU（%）','三项均值（%）','另列 mAP75（%）']]
for ep in range(1,41):
    lr.append([ep, float(full[ep-1]['head_lr'])*3.5e-5/.00065,full[ep-1]['head_lr'],lr2[ep-1]['lr'] if ep<=30 else ''])
    def val(k): return mean(float(a[ep-1][k]) for a in loss)
    sl.append([ep,val("total"),val("bce"),val("varifocal")+3*val("giou")+.75*val("dfl"),val("ce")+.5*val("dice")+.35*val("aux"),val("kd"),full[ep-1]['total']])
    if ep>=4: assert abs(sl[-1][1]-(4*sl[-1][2]+.45*sl[-1][3]+1.8*sl[-1][4]+sl[-1][5]))<1.e-5
    if ep%5==0:
        sub=[t for t in rows if t['run'] in dev and t['mode']=='native' and t['checkpoint']==f'fp32_e{ep:02d}_576']
        assert sorted(t['run'] for t in sub)==dev
        ev.append([ep,*[round(100*mean(float(t[k]) for t in sub),6) for k in ('F1','AP50','mIoU','mean','AP75')]])
dump('P05_全量训练逐轮学习率.csv',lr)
dump('P07_逐轮训练损失.csv',sl)
dump('P07_内部三折验证指标.csv',ev)
print('internal selection',ev[4],ev[6],ev[-1])
def stat(v):
    return np.array([v['classification_macro']['accuracy'],v['F1'],v['AP50'],v['mIoU'],v['segmentation_macro']['Dice'],v['mean'],v['AP75']])*100
a,b=[readjs(m/'validation'/name) for name in ['native/scores.json','scores.json']]
comparison=[['315 张验证图','分类宏 Accuracy','分类 Macro-F1','检测 mAP50','分割 mIoU','分割宏 Dice','三项均值','另列 mAP75','命中（个）','误报（个）','漏检（个）']]
def counts(r):
    return np.array([r['detection_at_0.5'][k] for k in ['TP','FP','FN']])
for name,vals,nums in [('基础三头（%）',stat(a),counts(a)),('完整输出（%）',stat(b),counts(b)),('完整减基础（百分点）',stat(b)-stat(a),counts(b)-counts(a))]:
    comparison.append([name,*np.round(vals,6),*nums])
dump('P08_验证集成绩.csv',comparison)
train,valid=outer()
def xml_rows(z,sid):
    tree=ET.fromstring(z.read(f'predictions/detection/{sid}.xml'))
    boxes=[]
    for o in tree.findall('object'):
        x,y,x2,y2=[int(o.findtext('bndbox/'+n)) for n in ['xmin','ymin','xmax','ymax']]
        boxes.append([x-1,y-1,x2,y2,NAMES.index(o.findtext('name')),float(o.findtext('confidence'))])
    return np.array(boxes).reshape(-1,6)
def agg(p,g,t):
    choice=p[:,5]>=t
    k=match(p[choice],g)
    n=int((k>=0).sum())
    return [n,len(k)-n,len(g[1])-n]
with ZipFile(m/'validation/predictions.zip') as z:
    pairs={sid:(xml_rows(z,sid),annotation(sid)[1:]) for sid in valid}
    thresholds=[['完整模型评估范围','显示阈值','命中框数','误报框数','漏检目标数','标注目标数','显示框数','微平均精确率（%）','微平均召回率（%）']]
    for section,selected in [('315 张验证图',valid), *[(q,[q]) for q in ['2010_003127','2008_005214','2008_003003']]]:
        for th in (.5,.20,.15,0.):
            tp,fp,fn=np.array([agg(*pairs[sid],th) for sid in selected]).sum(axis=0)
            thresholds.append([section,f'{th:.2f}' if th else '全部导出框',tp,fp,fn,tp+fn,tp+fp,round(tp/(tp+fp)*100,4),round(tp/(tp+fn)*100,4)])
    for row in thresholds[:5]: print(row)
    dump('P10_验证集与单图阈值对照.csv',thresholds)
    print("plane",thresholds[5:9])
    for sid,p in [('2010_003127',pairs['2010_003127'][0]),('2011_003019',None)]:
        if p is None:
            with ZipFile(m/'test700/predictions.zip') as f: p=xml_rows(f,sid)
        result=readjs(temp/(sid+'.jpg.json'))
        assert len(p)==len(result['boxes'])
        for row,bb in zip(p,result['boxes']):
            assert np.array_equal(row[:4]+[1,1,0,0],bb['xyxy']) and NAMES[int(row[4])]==bb['category'] and abs(row[5]-bb['confidence'])<1.e-6
        print(sid,'UI detection results match exported XML')
print('data ready')
