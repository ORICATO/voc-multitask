"""Read the locked VOC run, validate counts and score provenance, export data to the offline report renderer."""
from pathlib import Path
import numpy as np,sys,json,base64,csv,io,hashlib
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
root=out.parents[1]/"最新模型_VOC_1214"
ab=root/"数据增强消融"
sys.path.insert(0,str(ab))
import env,protocol as pr,metrics
from exports import read_export
def read(p):return pr.read(p)
def b64(b):return base64.b64encode(b).decode('ascii')
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
tr,va=pr.outer()
te=(pr.DATA/'split_test.txt').read_text('utf-8-sig').split()
assert len(te)==len(set(te))==700 and not set(te).intersection(tr+va)
sp=pr.ROOT/'splits'
audit=read(sp/'audit.json')
folds=read(sp/'folds.json')
s=read(ab/'runs/summary.json')
assert audit['train']==s['train']==pr.idsha(tr)
assert audit['validation']==s['validation']==pr.idsha(va)
assert pr.sha(sp/'folds.json')==audit['fold_sha']
assert [(len(a),len(b)) for a,b in map(pr.split,range(4))]==[(943,315),(944,314),(943,315),(944,314)]
assert len(set(tr+va))==1573 and set(folds)==set(tr)
assert s['paired_draws']==2000
counts=rows(sp/'train_counts.csv')
labels=pr.targets(tr+va)
def check(i):
    x,m,b,c=pr.load(i)
    return (hashlib.sha256(x.tobytes()).hexdigest(),np.bincount(c,minlength=20),np.bincount(m.ravel(),minlength=256)[1:21],m.shape)
with ThreadPoolExecutor(max_workers=5) as pool:
    digests,boxes,pixels,shapes=zip(*pool.map(check,tr+va))
assert len(set(digests))==1573
assert [r['rgb_sha256'] for r in rows(sp/'train_audit.csv')]==list(digests[:len(tr)])
boxes=np.stack(boxes);pixels=np.stack(pixels)
assert np.all((boxes>0)==(labels>=0))
ti,vi=slice(len(tr)),slice(len(tr),None)
assert pr.stratify(tr,np.c_[labels[ti]==1,boxes[ti]>=2,pixels[ti]>0])==folds
assert (boxes[ti].sum(),boxes[vi].sum())==(2620,676)
print('split RGB, folds, labels, box counts verified')
classes=[]
for i,name in enumerate(pr.NAMES):
    x=counts[i]
    assert x['category']==name and int(x['positive'])==(labels[ti,i]==1).sum() and int(x['boxes'])==boxes[ti,i].sum()
    assert int(x['pixels'])==pixels[ti,i].sum()
    classes.append(dict(name=name,tr=int((labels[ti,i]==1).sum()),va=int((labels[vi,i]==1).sum()),
                        trBoxes=int(boxes[ti,i].sum()),vaBoxes=int(boxes[vi,i].sum())))
cs=io.StringIO()
cw=csv.writer(cs);cw.writerow(['图像编号','外层划分','训练集内部折号','分类正类数','检测框数','高度','宽度'])
for j,sid in enumerate(tr+va):cw.writerow([sid,'训练' if sid in folds else '验证',folds.get(sid,''),int((labels[j]==1).sum()),int(boxes[j].sum()),*shapes[j]])
resultsfile=root/'汇报数据/数据增强消融.csv'
cisfile=ab/'配对区间.csv'
csvs=[b64(cs.getvalue().encode('utf-8-sig')),b64(resultsfile.read_bytes()),b64(cisfile.read_bytes())]
keys=['F1','AP50','AP75','mIoU','mean']
zh=['Macro-F1','mAP50','mAP75','mIoU','三项均值']
cn=['基础三头','完整模型']
def verify():
    ev=s['evidence']
    for k in ('policy','init'):assert len({d[k] for d in ev.values()})==1
    for g in 'ABC':
        base=ab/'runs'/g if g!='C' else env.ARCH
        assert read(base/'config.json')['init_state']==ev[g]['init']
        assert read(base/'config.json')['train_hash']==s['train']==read(base/'regions/config.json')['fit']
        assert read(base/'complete.json')['optimizer_steps']==4200 and read(base/'regions/complete.json')['steps']==6300
        for key in ('native','full'):
            loc=ab/'runs'/g/'validation'/('native' if key=='native' else '')
            score=read(loc/'scores.json')
            record=read(loc/'verified.json')
            assert record['ids']==s['validation'] and record['images']==315 and record['weight']==ev[g]['weight']
            assert pr.sha(loc/'predictions.zip')==record['export_sha256']==ev[g]['outputs'][key]['archive']
            vals=s['percent'][key][g]
            assert abs(sum(vals[i] for i in (0,1,3))/3-vals[4])<1e-10
            for i,k in enumerate(keys):
                assert abs(vals[i]-score[k]*100)<1e-9 and abs(vals[i]-ev[g]['outputs'][key]['metrics'][k]*100)<1e-9
    for r in rows(resultsfile):
        model=('native','full')[cn.index(r['输出'])]
        g=r['组别或对照']; p=s['percent'][model]
        for j,label in enumerate(zh):
            q=p[g[0]][j] if r['单位']=='%' else p[g[0]][j]-p[g[-1]][j]
            assert abs(q-float(r[label]))<.000051
    for r in rows(cisfile):
        model=('native','full')[cn.index(r['输出'])]
        g=r['对比']; idx=zh.index(r['指标'])
        iv=s['interval_fraction'][model][g[0]+g[-1]][keys[idx]]
        assert max(abs(100*v-float(r[l])) for v,l in zip(iv,['下限','上限']))<.000051
        assert abs(s['percent'][model][g[0]][idx]-s['percent'][model][g[-1]][idx]-float(r['差值（百分点）']))<.000051
    print('6 prediction archives, scores and confidence intervals verified')
verify()
def ref(sid):
    x,m,b,c=pr.load(sid)
    h,w=m.shape
    return dict(id=sid,w=w,h=h,jpg=b64(pr.paths(sid)[0].read_bytes()),mask=b64(m.tobytes()),boxes=b.astype(int).tolist(),classes=c.tolist())
hero=ref('2009_002317')
assert hero['id'] in tr and hero['classes']==[13,14]
examples=read(ab/'样例参数.json')
samples=np.load(ab/'runs/examples.npz')
import data,torch,random
torch.set_num_threads(2)
g=examples['B']
ds=data.TrainData.__new__(data.TrainData)
ds.data=[pr.load(g['main'])]
ds.y=pr.targets([g['main']])
raw=ds.batch([0],g['side'],0,g['seed'])
assert np.allclose(raw[3][0].numpy(),g['boxes'])
torch.manual_seed(142)
aug=data.prepare(raw,'cpu')
actual=aug[0][0].permute(1,2,0).numpy()*[.229,.224,.225]+[.485,.456,.406]
assert np.array_equal(np.rint(actual.clip(0,1)*255).astype(np.uint8),samples['B'])
precolor=b64(raw[0][0].numpy().tobytes())
torch.manual_seed(142)
values=[.8+.4*torch.rand(1).item(),.68+.64*torch.rand(1).item(),.84+.32*torch.rand(1).item(),*(.92+.16*torch.rand(3)).tolist()]
print('B color parameters',values)
r=random.Random(examples['C']['seed'])
assert r.random()<.22 and [round(r.uniform(.4,.6)*512) for _ in range(2)]==[265,207]
for g,t in examples.items():
    assert t['main'] in tr and t['side']==samples[g].shape[0]
    t.update(rgb=b64(samples[g].tobytes()),mask=b64(samples[g+'mask'].tobytes()),w=t['side'],h=t['side'])
cases=[ref(sid) for sid in ('2008_001610','2010_000788')]
for g in 'ABC':
    pres,d,segs=read_export(ab/'runs'/g/'validation/predictions.zip',va,shapes[vi])
    for case in cases:
        i=va.index(case['id'])
        img,m,b,c=pr.load(case['id'])
        assert len(b)==1
        k=c[0];hit=d[i][d[i][:,4]==k][0]
        assert hit[5]>=.5
        pred=segs[i]
        ciou=float(metrics.ious(metrics.confusion(pred,m))[k+1])
        valid=m!=255
        fp=int(np.sum(valid&(pred==k+1)&(m!=k+1)));fn=int(np.sum(valid&(pred!=k+1)&(m==k+1)))
        case[g]=dict(mask=b64(pred.tobytes()),box=hit[:4].astype(int).tolist(),iou=float(metrics.pairs(hit[None,:4],b)[0][0]),
                     mi=ciou,fp=fp,fn=fn)
        print(g,case['id'],hit[:4],ciou,'fp fn',fp,fn)
payload=dict(classes=classes,folds=audit['folds'],downloads=csvs,hero=hero,examples=examples,cases=cases,precolor=precolor,colorParams=values,
             scores=s['percent'],cis=s['interval_fraction'],hashes=[s['train'],s['validation']])
(out/'data.json').write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')),'utf8')
