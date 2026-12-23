from pathlib import Path
import math,json,hashlib,csv,re,zipfile,io,sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
here=Path(__file__).parent
dest=Path("最新模型_VOC_1214").resolve()
out=dest/"模型与对照/VOC_1214"
extra=dest/"复现数据"
def read(f):return json.loads(f.read_text('utf-8-sig'))
def digest(f):
    with f.open('rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def ids(f):return f.read_text('utf-8-sig').split()
copied=rows(here/'copied.csv')
files={r['relative_path']:r['sha256'] for r in copied}
assert len(copied)==len(files)
assert all((dest/r['relative_path']).stat().st_size==int(r['bytes']) for r in copied)
def d(f):return files[f.relative_to(dest).as_posix()]
report={'copied_files':len(copied),'copied_bytes':sum(int(r['bytes']) for r in copied)}
for f in [out/'SHA256SUMS.txt',out/'test700/SHA256SUMS.txt']:
    lines=f.read_text('utf-8-sig').splitlines()
    for line in lines:
        expect,path=line.split('  ',1)
        assert expect==d(f.parent/path),path
    report[f.relative_to(dest).as_posix()]=len(lines)
meta=read(out/'model/VOC_ConvNeXtV2_Base.json')
assert d(out/'model/VOC_ConvNeXtV2_Base.pth')==meta['sha256']==read(out/'validation/verified.json')['weight']==read(out/'test700/manifest.json')['weight']
assert d(extra/'预训练权重/convnextv2_base_22k_224_ema.pt')==meta['original_pretraining']
assert d(extra/'预训练权重/rtdetrv2_r50vd_6x_coco_ema.pth')==read(out/'experiments/training/Full/config.json')['teacher']['sha']
assert d(extra/'阶段权重/Full/ema_30.pt')==meta['core_checkpoint']
assert d(extra/'阶段权重/Full/regions/ema_30.pt')==meta['region_checkpoint']
assert d(extra/'阶段权重/D3/locked_review.pth')==read(out/'review/verified.json')['weight']
assert d(extra/'VOC700训练集.zip')==read(out/'test700/assessment.json')['labels_sha256']
assert d(out/'recipe/policy.json')==d(extra/'折外校准/D576/policy.json')==meta['policy']
assert d(out/'recipe/locked.json')==meta['prescription']
assert all(d(out/'src'/(module+'.py'))==h for module,h in meta['code'].items())
report['weights']=meta['sha256']
data=extra/'VOCdataset'
tr=ids(out/'splits/train_ids.txt');val=ids(out/'splits/validation_ids.txt');test=ids(data/'split_test.txt')
assert [len(x) for x in [tr,val,test]]==[1258,315,700] and len(set(tr+val+test))==2273
assert set(tr+val)==set(ids(data/'split_trainval.txt'))
assert set(test)=={p.stem for p in (data/'test/test_images').glob('*.jpg')}
assert all(t['sha256']==d(data/'test/test_images'/(t['id']+'.jpg')) for t in rows(out/'test700/image_checksums.csv'))
for key,fmt in [('images','jpg'),('annotations','xml'),('segmentations','png')]:
    assert set(val+tr)=={p.stem for p in (data/'trainval'/('trainval_'+key)).glob('*.'+fmt)}
labels=list((data/'trainval/trainval_classification').glob('*_trainval.txt'))
assert len(labels)==20
for file in labels:assert set(ids(file)[0::2])==set(tr+val)
folds=read(out/'splits/folds.json')
for k in range(3):
    path=extra/f'折外校准/D{k}/regions/cache_30_576'
    ids_k=[i for i in tr if folds[i]==k]
    assert set(ids_k)=={p.stem for p in path.glob('*.npz')}
    assert read(path/'meta.json')['images']==hashlib.sha256(('\n'.join(ids_k)+'\n').encode()).hexdigest()
report['records']={'train':len(tr),'val':len(val),'test':len(test),'oof':sum(1 for i in tr if folds[i]!=3)}
for p in dest.rglob('*.zip'):
    if 'local' in p.parts:continue
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        if p.name=='predictions.zip' and p.parent.name in ['validation','review','test700']:
            assert len(z.namelist())=={'validation':650,'review':648,'test700':1420}[p.parent.name]
        if p.name=='VOC_Multitask_Source.zip':
            assert not any(n.lower().endswith(('.pt','.pth','.safetensors','.jpg','.png','.pyc')) for n in z.namelist())
            for n in z.namelist():
                assert hashlib.sha256(z.read(n)).hexdigest()==d(out/n.split('/',1)[1]),n
        report[p.relative_to(dest).as_posix()]=len(z.namelist())
print('files, hashes, data, weight and ZIP checks OK',flush=True)
sid='2010_001908'
sample=read(here/'inference/prediction.json')
prob=next(r for r in rows(out/'validation/class_probabilities.csv') if r['id']==sid)
maxdiff=max(abs(float(prob[n])-x) for n,x in zip(sample['classes'],sample['probability'],strict=True))
assert maxdiff<1e-6
with zipfile.ZipFile(out/'validation/predictions.zip') as z:
    assert np.array_equal(np.array(Image.open(here/'inference/mask.png')),np.array(Image.open(io.BytesIO(z.read('predictions/segmentation/'+sid+'.png')))))
    boxes=ET.fromstring(z.read('predictions/detection/'+sid+'.xml')).findall('object')
    for b,f in zip(boxes,sample['boxes'],strict=True):
        assert b.findtext('name')==f['category'] and abs(float(b.findtext('confidence'))-f['confidence'])<1e-7
        assert [int(b.findtext('bndbox/'+axis)) for axis in ['xmin','ymin','xmax','ymax']]==f['xyxy']
    for c,flag in zip(sample['classes'],sample['present'],strict=True):
        y=dict(line.split() for line in z.read('predictions/classification/'+c+'_predictions.txt').decode().splitlines())
        assert (y[sid]=='1')==flag
report['cuda_sample']={'id':sid,'labels':sample['positive'],'max_score_error':maxdiff,'all_boxes_verified':len(boxes),'mask_identical':True}
count=0
for f in dest.rglob('*.md'):
    if 'local' in f.parts:continue
    text=f.read_text('utf-8-sig')
    for link in re.findall(r'\]\(([^)]+)\)',text):
        if link.startswith(('https://','http://','#')):continue
        path=(f.parent/link).resolve()
        assert path.is_relative_to(dest) and path.exists(),(str(f),link)
        count+=1
    if f.parent==dest:
        for b in text.split('\n\n'):
            if b.startswith('|'):assert len({s.count('|') for s in b.splitlines()})==1
report['relative_links']=count
(dest/'tools/归档核验.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print(report,flush=True)
with (dest/'校验清单.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['相对路径','字节数','SHA-256'])
    for p in sorted(dest.rglob('*')):
        if not p.is_file() or p==dest/'校验清单.csv':continue
        rel=p.relative_to(dest).as_posix()
        w.writerow([rel,p.stat().st_size,files[rel] if rel in files else digest(p)])
