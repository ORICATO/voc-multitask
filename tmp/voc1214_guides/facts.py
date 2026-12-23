"""Only read the archived project. Verify sources before rendering the two local guides."""
import base64, csv, hashlib, io, json, random, re, statistics, zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'最新模型_VOC_1214'
MODEL=BASE/'模型与对照/VOC_1214'
RAW=BASE/'复现数据/VOCdataset'
EXP=MODEL/'experiments'
FULL=EXP/'training/Full'
REPORT=BASE/'汇报数据'
FIG=BASE/'模型结构图'
def read(p): return p.read_text('utf-8-sig')
def data(p): return json.loads(read(p))
def rows(p): return list(csv.DictReader(io.StringIO(read(p))))
def ids(p): return read(p).split()
def matches(p, expected):
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert digest==expected,(p,digest,expected)
def b64(b):return base64.b64encode(b).decode('ascii')
def uri(path):
    fmt={'.jpg':'image/jpeg','.svg':'image/svg+xml','.png':'image/png','.csv':'text/csv;charset=utf-8','.json':'application/json'}
    return 'data:'+fmt[path.suffix]+';base64,'+b64(path.read_bytes())
def pct(row,keys=('F1','AP50','AP75','mIoU','mean')):return [100*float(row[k]) for k in keys]
def check_close(a,b,epsilon=0.00006):
    assert len(a)==len(b) and max(abs(x-y) for x,y in zip(a,b))<epsilon,(a,b)
def delta(a,b): return [x-y for x,y in zip(a,b)]
def averages(scores): return [mean(v) for v in zip(*scores)]
split=MODEL/'splits'
train,val=[ids(split/(k+'_ids.txt')) for k in ('train','validation')]
all_ids=ids(RAW/'split_trainval.txt')
random.Random(42).shuffle(all_ids)
test=ids(RAW/'split_test.txt')
fold=data(split/'folds.json')
assert all_ids==train+val and [len(set(v)) for v in (train,val,all_ids,test,all_ids+test)]==[1258,315,1573,700,2273]
assert set(train)==set(fold) and Counter(fold.values())=={0:315,1:314,2:315,3:314}
shape=data(FIG/'前向尺寸核验.json')
finger=data(MODEL/'model/VOC_ConvNeXtV2_Base.json')
rule=data(MODEL/'recipe/recipe.json')
locked=data(MODEL/'recipe/locked.json')
assert rule==shape['policy'] and rule['side']==576 and rule['threshold']==.62 and rule['blend']==.2 and rule['refine']==.45
assert shape['sha256']==finger['sha256'] and sum(shape['parameters'].values())==finger['parameters']==94412659
assert shape['outputs']['core.backbone'][0]['output']==[[1,128,144,144],[1,256,72,72],[1,512,36,36],[1,1024,18,18]]
assert shape['depths']==[3,3,27,3]
assert locked['epoch']==locked['region_epoch']==30 and locked['soup']==[]
cfg=data(FULL/'config.json')
extra=data(FULL/'regions/config.json')
assert cfg['n_train']==extra['n_train']==1258 and cfg['train_hash']==extra['fit']==finger['train']
assert cfg['parameters']==92301290 and extra['parameters']==2111369
assert cfg['teacher']['blocks']==['backbone','encoder']
assert extra['init']==finger['core_checkpoint'] and cfg['args']['kd']==1.
for part,file in (('core',cfg),('extra',extra)):
    assert all(file['args'][k]==v for k,v in locked[part].items())
for k,v in (locked['code']|cfg['source_hash']).items():matches(MODEL/'src'/(k+'.py'),v)
matches(MODEL/'recipe/locked.json',finger['prescription'])
assert all(data(MODEL/'recipe/policy.json')[k]==v for k,v in rule.items())
matches(MODEL/'recipe/policy.json',locked['policy'])
matches(MODEL/'model'/finger['file'],finger['sha256'])
matches(BASE/'复现数据/阶段权重/Full/ema_30.pt',finger['core_checkpoint'])
matches(BASE/'复现数据/阶段权重/Full/regions/ema_30.pt',finger['region_checkpoint'])
assert data(FULL/'complete.json')['optimizer_steps']==4200 and data(FULL/'regions/complete.json')['steps']==6300
start={r['run']:r for r in rows(EXP/'starts.csv')}
assert len(start)==9 and len(set(d['full_state'] for d in start.values()))==1
for f in '012':
    assert start['D'+f]['train_hash']==start['A'+f]['train_hash']
    assert start['D'+f]['held_hash']==start['A'+f]['held_hash']
valinfo=data(MODEL/'validation/verified.json')
testinfo=data(MODEL/'test700/manifest.json')
assert valinfo['weight']==testinfo['weight']==finger['sha256']
assert valinfo['backbone_calls']==315 and testinfo['backbone_calls']==700 and valinfo['roundtrip'] and testinfo['roundtrip']
scores={name:pct(data(MODEL/name/'scores.json')) for name in ('review','validation','validation/native','test700')}
for v in scores.values():check_close([v[-1]],[mean((v[0],v[1],v[3]))])
oldnew=rows(MODEL/'test700/comparison.csv')
oldval,oldtest=pct(oldnew[2]),pct(oldnew[3])
formal=scores['validation']
native=scores['validation/native']
testing=scores['test700']
check_close(formal,pct(oldnew[0]))
check_close(testing,pct(oldnew[1]))
for file,vals in [('整模型对比',[oldval,formal,delta(formal,oldval),oldtest,testing,delta(testing,oldtest)]),
                  ('三任务协同消融',[native,formal,delta(formal,native)])]:
    for row,v in zip(rows(REPORT/(file+'.csv')),vals):
        check_close(list(map(float,list(row.values())[3:8])),v)
cover=next(r for r in rows(MODEL/'test700/box_coverage.csv') if r['group']=='small' and r['IoU']=='0.5')
assert [cover[k] for k in ('GT','old_matched','matched')]==['193','81','104']
cv=next(r for r in rows(MODEL/'comparison/size.csv') if r['size']=='small' and r['iou']=='0.5')
assert [cv[k] for k in ('gt','before','after')]==['33','19','17']
fp=rows(EXP/'checkpoint_scores.csv')
def ckpts(series,epoch):
    v=[pct(r) for r in fp if r['mode']=='native' and r['checkpoint']==f'fp32_e{epoch:02d}_576' and r['run'] in [series+str(n) for n in range(3)]]
    assert len(v)==3
    return v
curve={e:averages(ckpts('D',e)) for e in range(5,41,5)}
noks=averages(ckpts('A',30))
yesks=curve[30]
kd=rows(REPORT/'蒸馏对照.csv')
for i,v in enumerate([noks,yesks,delta(yesks,noks)]):
    check_close(list(map(float,list(kd[i+6].values())[6:])),v)
dev={r['run']:r for r in rows(EXP/'development.csv')}
for run in ('D576','Aext','Aext512','D512'):
    byfold=[pct(r) for r in rows(EXP/'development_by_fold.csv') if r['run']==run]
    check_close(averages(byfold),pct(dev[run]))
    check_close([min(r[-1] for r in byfold),statistics.pstdev(r[-1] for r in byfold)],pct(dev[run],['worst','sd']))
rank=[r for r in rows(EXP/'Drank.csv') if float(r['move'])==.45]
check_close([float(rank[1]['AP50'])],[float(dev['D576']['AP50'])])
aug=[list(map(float,list(r.values())[4:])) for r in rows(REPORT/'数据增强消融.csv') if r['输出']=='完整模型' and r['单位']=='%']
assert len(aug)==3
check_close(aug[2],formal)
jointlog=rows(FULL/'loss.csv')
roilog=rows(FULL/'regions/loss.csv')
assert len(jointlog)==40 and len(roilog)==30
assert jointlog[29]['step']=='9450'
photo='2010_001908'
case='2009_002415'
cl={r['id']:r for r in rows(MODEL/'validation/class_probabilities.csv')}
check_close([float(cl[photo][k]) for k in ['dog','person']],list(shape['probability'].values()))
assert round(float(cl[case]['diningtable']),3)==.553
with zipfile.ZipFile(MODEL/'validation/predictions.zip') as archive:
    root=ET.fromstring(archive.read('predictions/detection/'+photo+'.xml'))
    pred_mask='data:image/png;base64,'+b64(archive.read('predictions/segmentation/'+photo+'.png'))
    allboxes=root.findall('object')
    seen=[b for b in allboxes if float(b.findtext('confidence'))>=.50]
    assert len(allboxes)==shape['final_count']==46 and len(seen)==2
    for b,a in zip(seen,shape['display']):
        x,y,X,Y=[int(b.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
        check_close([x-1,y-1,X,Y,float(b.findtext('confidence'))],a[:4]+[a[-1]])
sample=uri(RAW/('trainval/trainval_images/'+photo+'.jpg'))
print('Checked split, config, code and checkpoint hashes, 315/700 scores, D0-D2, overlays and both stages.')
print('Three-fold means at 30 and 40',curve[30],curve[40])
