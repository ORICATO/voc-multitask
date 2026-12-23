from paths_cv import *
from hashlib import sha256
import numpy as np
from PIL import Image
import random
from zipfile import ZipFile
import xml.etree.ElementTree as ET
os.environ["VOC_DATA"]=str(d)
sys.path[:0]=[str(m/"src"),str(m/"local/lib")]
from protocol import outer, targets, annotation, paths, NAMES
from metrics import match, ious, confusion, report
from exports import read_export

train,val=outer()
test=(d/"split_test.txt").read_text(encoding='utf-8-sig').split()
assert not set(test).intersection(train+val) and len(set(test))==700
assert '2011_003019' in test and '2008_003369' in train
assert all(i in val for i in ['2008_003003','2010_003127','2008_005214'])
print("splits verified",len(train),len(val),len(test))
w=m/'model/VOC_ConvNeXtV2_Base.pth'
assert sha256(w.read_bytes()).hexdigest()==readjs(m/'validation/verified.json')['weight']==readjs(m/'test700/manifest.json')['weight']
print('checkpoint verified')
sid='2011_003019'
tprobs=next(x for x in readcsv(m/'test700/class_probabilities.csv') if list(x.values())[0]==sid)
with ZipFile(m/'test700/predictions.zip') as z:
    tree=ET.fromstring(z.read('predictions/detection/'+sid+'.xml'))
    print(sid,[(k,round(float(v),4)) for k,v in list(tprobs.items())[1:] if float(v)>=0.62],[(o.findtext('name'),round(float(o.findtext('confidence')),4)) for o in tree.findall('object') if float(o.findtext('confidence'))>=.5])
annotations=[annotation(s) for s in val]
gts=[(b,c) for _,b,c in annotations]
masks=[np.asarray(Image.open(paths(s)[2])) for s in val]
y=targets(val)
rsets=[('full',m/'validation/predictions.zip',m/'validation/scores.json'),('direct',base/'验证集逐图对比/基础三头_验证315.zip',m/'validation/native/scores.json')]
for tag,arch,scores in rsets:
    present,preds,seg=read_export(arch,val,[a[0] for a in annotations])
    mats=np.stack([confusion(p,t) for p,t in zip(seg,masks)])
    check=report(y,present,gts,preds,mats)
    ref=readjs(scores)
    for k in check: assert abs(check[k]-ref[k])<1e-10, (tag, k,check[k], ref[k])
    tp=fp=fn=0
    for pred,gt in zip(preds,gts):
        idx=match(pred,gt)>=0
        hits=int((idx&(pred[:,-1]>=.50)).sum())
        tp+=hits
        fp+=int((pred[:,-1]>=.50).sum())-hits
        fn+=len(gt[0])-hits
    print(tag,check, (tp,fp,fn))
    assert dict(TP=tp,FP=fp,FN=fn).items()<=ref['detection_at_0.5'].items()
    for sid in ['2008_003003','2010_003127','2008_005214'] if tag=='full' else ['2008_003003']:
        i=val.index(sid)
        gt=gts[i]
        p=preds[i]
        a=match(p,gt)
        print(tag,sid,'class',np.array(NAMES)[present[i]].tolist(),'mIoU',np.nanmean(ious(mats[i])), [(NAMES[int(x[4])],round(x[5],4),int(j)) for x,j in zip(p,a) if x[5]>=.15], 'count',len(gt[0]))
        print('class IoU', [(x,round(v*100,4)) for x,v in zip(['bg']+NAMES,ious(mats[i])) if np.isfinite(v)])
        for th in (.5,.2,.15,0):
            valid=p[:,-1]>=th
            h=(valid & (a>=0)).sum()
            print('threshold',th,'TP',h,'FP',valid.sum()-h,'FN',len(gt[0])-h)
sys.path.insert(0,str(base/'数据增强消融'))
from augment import TrainData
class Fetch:
    def __init__(self,ids):
        self.ids=ids
    def __getitem__(self,i):
        from protocol import load
        print('sample',self.ids[i])
        return load(self.ids[i])
    def __len__(self):
        return len(self.ids)
ds=TrainData.__new__(TrainData)
ds.ids=train
ds.data=Fetch(train)
ds.y=targets(train)
ds.rare=np.nonzero((ds.y[:,(ds.y==1).sum(0)<len(train)*.055]==1).any(1))[0].tolist()
for k,ex in readjs(base/'数据增强消融/样例参数.json').items():
    ds.mode={'A':'none','B':'basic','C':'full'}[k]
    _,_,mask,b,c,lab=ds.one(ds.ids.index(ex['main']),ex['side'],.22 if k=='C' else 0.,random.Random(ex['seed']))
    assert np.allclose(b,ex['boxes']) and list(c)==ex['classes']
    print(k, 'positives',np.array(NAMES)[lab==1].tolist(),'ignored',np.array(NAMES)[lab==0].tolist())
