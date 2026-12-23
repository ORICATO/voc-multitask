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
import shutil,random
raw=sorted(ls(d/'VOCdataset/split_trainval.txt'));random.Random(42).shuffle(raw)
assert raw==tr+ids
assert set(ids)==set(ls('development_ids.txt'))|set(ls('review_ids.txt'))
j=table(e/'逐目标匹配.csv')
cases={}
for i in '2008_003379 2009_000074 2010_001131 2010_000588 2008_000923 2009_003815 2008_007392'.split():
 assert i in ids
 origin=im/f'trainval_images/{i}.jpg'
 shutil.copyfile(origin,w/(i+'.jpg'))
 c=cases[i]={'size':list(Image.open(origin).size)}
 for alg in ('gt','r'):
  x=np.array(Image.open(im/f'trainval_segmentations/{i}.png') if alg=='gt' else Image.open(io.BytesIO(z.read(f'predictions/segmentation/{i}.png'))))
  assert x.dtype==np.uint8
  x.tofile(i+alg+'.bin')
  c[alg]=[[a, int(np.sum(x==a))] for a in range(1,21) if (x==a).any()]
 c['boxes']=[dict(cat=v['类别'],gt=[float(k) for k in v['标注框'].split(',')],r=[float(k) for k in v['R参考框'].split(',')],old=[float(k) for k in v['S+参考框'].split(',')],score=float(v['R参考框分数'])) for v in j if v['图片']==i and v['IoU门槛']=='0.5']
 print(i,c['size'], c['gt'], c['r'])
json.dump(cases,open('cases.json','w',encoding='utf-8'),ensure_ascii=False)
a=table(r.parent/'E27C_小目标检测改进/方案分组评估.csv')
print([(h['recipe'],h['AP50'],h['mean']) for h in a if h['split']=='validation'][:5])
print(table(r/'训练记录/dense/history.csv')[23])
print([q for q in table(e/'metrics.csv') if q['recipe']=='R' and q['split']=='validation'][0]['mean'])

