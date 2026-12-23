from pathlib import Path
import csv, json, zipfile,io,os,numpy as np, xml.etree.ElementTree as ET
from PIL import Image
w=Path.cwd()
d=Path(os.environ['SRCV'])
r=Path(os.environ['REXP'])
b=d/'基线（不包括权重）'
im=d/'VOCdataset/trainval'
e=r/'评估'
z=zipfile.ZipFile(e/'验证集315预测.zip')
def ls(path):return (r/path).read_text(encoding="utf-8-sig").split()
def table(path):return list(csv.DictReader(path.open(encoding="utf-8-sig")))
ids=ls('validation_ids.txt')
tr=ls('train_ids.txt')
assert len(set(ids))==315 and len(set(tr))==1258 and not (set(tr)&set(ids))
print('same as provisional?',len(set(ids)&set(ls(d/'小组方案与划分/划分/val_ids.txt'))))
def dic(t):return {a:int(b) for a,b in (s.split() for s in t.splitlines() if s.strip())}
names='aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
zh='飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视'.split()
gt=[dic((im/f'trainval_classification/{n}_trainval.txt').read_text(encoding='utf-8-sig')) for n in names]
pr=[dic(z.read(f'predictions/classification/{n}_predictions.txt').decode('utf-8-sig')) for n in names]
y=np.array([[g[i] for i in ids] for g in gt]);p=np.array([[g[i] for i in ids] for g in pr])
assert all(set(g)==set(ids) for g in pr)
train=np.array([[g[i] for i in tr] for g in gt])
tp=((y==1)&(p==1)).sum(1);fp=((y==-1)&(p==1)).sum(1);fn=((y==1)&(p==-1)).sum(1);tn=((y==-1)&(p==-1)).sum(1)
acc=(tp+tn)/(tp+tn+fp+fn)
f1=2*tp/(2*tp+fn+fp)
print('Accuracy F1 tp tn fp fn n difficult',acc.mean(),f1.mean(),tp.sum(),tn.sum(),fp.sum(),fn.sum(),(y==0).sum())
print('pos,train,val',list(zip(zh,(train==1).sum(1).tolist(),(y==1).sum(1).tolist())))
print('errors',[(n,int(t),int(f),int(l)) for n,t,f,l in zip(zh,tp,fp,fn) if f+l])
conf=np.zeros((21,21),np.int64);combos=[]
for j,i in enumerate(ids):
 target=np.array(Image.open(im/f'trainval_segmentations/{i}.png'))
 pred=np.array(Image.open(io.BytesIO(z.read(f'predictions/segmentation/{i}.png'))))
 assert target.shape==pred.shape
 v=target!=255;cm=np.bincount((21*target[v].astype('int')+pred[v]),minlength=441).reshape(21,21);conf+=cm
 a=cm.sum(0)+cm.sum(1)-cm.diagonal()
 u={(['背景']+zh)[k]:round(float(cm[k,k]/a[k]),4) for k in range(1,21) if a[k]}
 rec=ET.fromstring(z.read(f'predictions/detection/{i}.xml'))
 objs=[(zh[names.index(o.findtext('name'))],round(float(o.findtext('confidence')),3)) for o in rec.iter('object') if float(o.findtext('confidence'))>=.5]
 lab=lambda arr:[zh[k] for k in np.flatnonzero(arr)]
 combos.append([i,lab(y[:,j]==1),lab(p[:,j]==1),u,objs,lab(y[:,j]==0)])
ioUs=conf.diagonal()/(conf.sum(0)+conf.sum(1)-conf.diagonal())
dice=2*conf.diagonal()/(conf.sum(0)+conf.sum(1))
print('mIoU Dice',ioUs.mean(),dice.mean())
assert abs(ioUs.mean()-0.8601119567789923)<1e-8 and abs(f1.mean()-0.9584140222173989)<1e-8
json.dump(combos,open('combos.json','w',encoding='utf-8'),ensure_ascii=False)
base=table(b/'results/baseline_metrics.csv'); val=table(e/'metrics.csv')
json.dump(dict(base=base,models=[v for v in val if v['split']=='validation'],per=[v for v in table(e/'by_class.csv') if v['recipe']=='R'],acc=acc.tolist(),dice=dice.tolist()),open('evidence.json','w',encoding='utf-8'),ensure_ascii=False)
for a in combos:
 if a[0] in '2010_001131 2008_003034 2010_002032 2009_003815 2008_005214 2008_000923 2009_002626 2010_000588 2010_003174 2008_005197 2008_000725'.split():print(a)
print('examples')
for a in [a for a in combos if len(a[1])>=2 and len(a[1])==len(a[4]) and a[1]==a[2] and len(a[3])>=2 and min(a[3].values())>.82][:9]:print(a)
