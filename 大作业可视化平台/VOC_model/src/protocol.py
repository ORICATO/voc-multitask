"""Fixed outer IDs. Internal folds are masks on the 1258 training records only."""
import os, hashlib, random, json, csv, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("VOC_WORK",ROOT/"work"))
DATA = Path(os.environ.get("VOC_DATA",ROOT/"VOCdataset"))
TV = DATA / "trainval"
NAMES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VALID_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
TIMM_SHA = "3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81"
def sha(file):
    with open(file,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def idsha(ids):return hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()
def read(file):return json.loads(Path(file).read_text('utf-8-sig'))
def save(file, obj):
    file=Path(file)
    file.parent.mkdir(parents=True,exist_ok=True)
    t=file.with_suffix(file.suffix+'.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()),'utf8')
    t.replace(file)
def table(file,rows):
    file=Path(file);file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
def outer():
    t,v=[(ROOT/f'splits/{s}_ids.txt').read_text('utf-8-sig').split() for s in ('train','validation')]
    a=(DATA/'split_trainval.txt').read_text('utf-8-sig').split()
    random.Random(42).shuffle(a)
    if (len(t),len(v),len(set(t+v)),t+v==a,idsha(t),idsha(v))!=(1258,315,1573,True,TRAIN_SHA,VALID_SHA):
        raise ValueError('Outer split changed')
    return t,v
def split(fold):
    t,v=outer()
    if fold==-1:return t,[]
    if fold not in range(4):raise ValueError(fold)
    idx=read(ROOT/'splits/folds.json')
    if set(idx)!=set(t) or sorted(list(idx.values()).count(j) for j in range(4))!=[314,314,315,315]:raise ValueError('Invalid development folds')
    return [s for s in t if idx[s]!=fold],[s for s in t if idx[s]==fold]
def targets(ids):
    keep=set(ids); labels=[]
    for c in NAMES:
        p=TV/'trainval_classification'/f'{c}_trainval.txt'
        d={k:int(v) for k,v in (line.split() for line in p.read_text('utf-8-sig').splitlines() if line.strip()) if k in keep}
        assert set(d)==keep and set(d.values())<={-1,0,1}
        labels.append([d[k] for k in ids])
    return np.array(labels,dtype=np.int8).T
def paths(i):
    return [TV/('trainval_'+p)/(i+e) for p,e in (('images','.jpg'),('annotations','.xml'),('segmentations','.png'))]
def annotation(i):
    im,xml,mask=paths(i)
    doc=ET.parse(xml)
    w,h=[int(doc.findtext('size/'+n)) for n in ('width','height')]
    bb=[];cat=[]
    for obj in doc.findall('object'):
        x,y,a,b=[int(obj.findtext('bndbox/'+n)) for n in ('xmin','ymin','xmax','ymax')]
        assert 1<=x<=a<=w and 1<=y<=b<=h,(i,x,y,a,b)
        bb.append([x-1,y-1,a,b]);cat.append(NAMES.index(obj.findtext('name')))
    return (h,w),np.array(bb,np.float32).reshape(-1,4),np.array(cat,np.int64)
def load(i):
    im,xml,mask=paths(i)
    sh,b,c=annotation(i)
    with Image.open(im) as f:x=np.array(f.convert('RGB'))
    with Image.open(mask) as f:m=np.array(f)
    assert x.shape[:2]==sh==m.shape and m.dtype==np.uint8 and not ((m>20)&(m!=255)).any(),i
    return x,m,b,c
def stratify(ids,lab):
    rng=np.random.default_rng(20261214)
    groups=np.full(len(ids),-1,int)
    cap=np.array([315,314,315,314])
    want=lab.sum(0)[None,:]*cap[:,None]/len(ids)
    while (groups<0).any():
        left=groups<0
        counts=lab[left].sum(0)
        if not counts.max():break
        j=np.where(counts>0,counts,1e9).argmin()
        order=np.nonzero(left&lab[:,j])[0];rng.shuffle(order)
        for i in order:
            rank=want[:,j]+.001*want[:,lab[i]].sum(1)+.0001*cap+rng.random(4)*1.e-5
            k=int(np.where(cap>0,rank,-np.inf).argmax())
            groups[i]=k;cap[k]-=1;want[k]-=lab[i]
    for i in np.nonzero(groups<0)[0]:
        k=int(cap.argmax());groups[i]=k;cap[k]-=1
    assert (cap==0).all()
    return dict(zip(ids,groups.tolist()))
def audit():
    from concurrent.futures import ThreadPoolExecutor
    t,v=outer();y=targets(t)
    def check(i):
        x,m,b,c=load(i)
        return dict(id=i,height=x.shape[0],width=x.shape[1],boxes=len(b),rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                    label_sha256=hashlib.sha256(m.tobytes()+b.tobytes()+c.tobytes()).hexdigest()),np.bincount(c,minlength=20),np.bincount(m.ravel(),minlength=256)[:21]
    with ThreadPoolExecutor(max_workers=5) as pool: stats,bc,mc=zip(*pool.map(check,t))
    bc=np.stack(bc);mc=np.stack(mc)
    assert np.array_equal(bc>0,y>=0)
    folds=stratify(t,np.c_[y==1,bc>=2,mc[:,1:]>0])
    save(ROOT/'splits/folds.json',folds)
    table(ROOT/'splits/train_audit.csv',stats)
    dist=[]
    for j,c in enumerate(NAMES):
        d=dict(category=c,positive=(y[:,j]>0).sum(),difficult=(y[:,j]==0).sum(),boxes=bc[:,j].sum(),pixels=mc[:,j+1].sum())
        for f in range(4):d['fold'+str(f)]=int((y[np.array(list(folds.values()))==f,j]>0).sum())
        dist.append(d)
    table(ROOT/'splits/train_counts.csv',dist)
    info=dict(train=idsha(t),validation=idsha(v),seed=42,counts=[len(t),len(v)],overlap=len(set(t)&set(v)),unique_train_rgb=len({r['rgb_sha256'] for r in stats}),boxes=int(bc.sum()),fold_sha=sha(ROOT/'splits/folds.json'),folds=[dict(fit=len(split(f)[0]),dev=len(split(f)[1]),min_class=min(row['fold'+str(f)] for row in dist)) for f in range(4)])
    save(ROOT/'splits/audit.json', info)
    print(info)
if __name__=='__main__':audit()
