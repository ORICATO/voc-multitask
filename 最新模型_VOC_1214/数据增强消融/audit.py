"""Re-score the six ZIP files from disk and check against a second metric implementation."""
import env
import csv,shutil
import numpy as np
from protocol import outer,idsha,sha,read,save,targets,load
from exports import read_export
from metrics import report,confusion,match
from uncertainty import distribution,interval
from audit_export import audit

KEYS=['F1','AP50','AP75','mIoU','mean']
LABELS=['Macro-F1','mAP50','mAP75','mIoU','三项均值']
GROUPS={'A':'无随机增强','B':'基础增强','C':'完整增强'}
OUTPUTS={'native':'基础三头','full':'完整模型'}
DIFFS=[('B','A'),('C','B'),('C','A')]

def folder(g):
    return env.ARCH if g=='C' else env.WORK/g

def losses(g,region=False):
    base=folder(g)/('regions' if region else '')
    with (base/'loss.csv').open(encoding='utf-8-sig') as f:
        rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    n=30 if region else 40
    assert [r['epoch'] for r in rows]==list(range(1,n+1))
    assert all(np.isfinite(list(r.values())).all() for r in rows)
    meta=read(base/'complete.json')
    if region:assert meta['steps']==6300
    else:
        assert meta['optimizer_steps']==4200 and meta['batches']==12600 and not meta['smoke']
        assert all(r['kd']>0 and r['step']==315*r['epoch'] for r in rows)
    return rows

def source(g,key):
    if g=='C':
        loc=env.REF/'validation'/('native' if key=='native' else '')
        out=env.WORK/g/'validation'/('native' if key=='native' else '')
        out.mkdir(exist_ok=True,parents=True)
        if key=='native':
            src=env.HOME/'验证集逐图对比/基础三头_验证315.zip'
            h=read(src.parent/'基础三头核验.json')['archive']
        else:
            src=loc/'predictions.zip'
            h=read(loc/'verified.json')['export_sha256']
        assert sha(src)==h
        for p in (src,loc/'scores.json'):
            dest=out/('predictions.zip' if p==src else 'scores.json')
            if not dest.exists():shutil.copyfile(p,dest)
            assert sha(dest)==sha(p)
        save(out/'verified.json',dict(split='validation',images=315,ids=idsha(outer()[1]),
            weight=read(env.REF/'validation/verified.json')['weight'],export_sha256=h,source=str(src.relative_to(env.HOME))))
        return out
    return env.WORK/g/'validation'/('native' if key=='native' else '')

def bootstrap75(gt,d):
    """Same image multiplicities and stable ranking as uncertainty.distribution."""
    n=len(gt)
    weights=np.random.default_rng(20261214).multinomial(n,[1/n]*n,2000)
    image=np.repeat(np.arange(n),[len(r) for r in d])
    hit=np.concatenate([match(p,t,.75)>=0 for p,t in zip(d,gt,strict=True)])
    raw=np.concatenate(d)
    order=np.argsort(-raw[:,5],kind='stable')
    total=weights@np.stack([np.bincount(c,minlength=20) for _,c in gt])
    result=np.zeros((len(weights),20))
    for k in range(20):
        idx=order[raw[order,4]==k]
        positive=hit[idx]
        for j in range(0,len(weights),100):
            part=slice(j,j+100)
            copies=weights[part,image[idx]]
            ranks=copies.cumsum(1)[:,positive]
            true=copies[:,positive]
            precision=true.cumsum(1)/np.maximum(1,ranks)
            envelope=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
            result[part,k]=(envelope*true).sum(1)/np.maximum(1,total[part,k])
    return result.mean(1)

def compute(groups='ABC'):
    tr,ids=outer()
    y=targets(ids)
    gt=[];masks=[]
    for sid in ids:
        _,m,b,c=load(sid)
        gt.append((b,c));masks.append(m)
    result={}; draws={};evidence={};strict={}
    ref=read(env.ARCH/'config.json')
    for g in groups:
        config=read(folder(g)/'config.json')
        for field in ('init_state','teacher','train_hash','software','steps_per_epoch','backbone_state'):
            assert ref[field]==config[field],field
        for reg in (True,False):
            rows=losses(g,reg);baseline=losses('C',reg)
            lr='lr' if reg else 'head_lr'
            assert [r[lr] for r in rows]==[r[lr] for r in baseline]
        model=env.REF/'model/VOC_ConvNeXtV2_Base.pth' if g=='C' else env.WORK/g/(g+'.pth')
        meta=read(model.with_suffix('.json'))
        assert sha(model)==meta['sha256'] and meta['policy']==sha(env.REF/'recipe/policy.json')
        evidence[g]=dict(weight=meta['sha256'],policy=meta['policy'],init=config['init_state'],outputs={})
        for key in OUTPUTS:
            loc=source(g,key)
            verify=read(loc/'verified.json')
            assert verify['weight']==meta['sha256'] and verify['ids']==idsha(ids) and verify['images']==315
            p,d,ms=read_export(loc/'predictions.zip',ids,[m.shape for m in masks])
            mats=np.stack([confusion(a,b) for a,b in zip(ms,masks,strict=True)])
            scores=report(y,p,gt,d,mats)
            expected=read(loc/'scores.json')
            assert all(abs(scores[k]-expected[k])<1e-12 for k in KEYS)
            audit(loc)
            evidence[g]['outputs'][key]=read(loc/'independent_check.json')
            result.setdefault(key,{})[g]=[float(scores[k])*100 for k in KEYS]
            draws.setdefault(key,{})[g]=distribution(y,p,gt,d,mats,draws=2000,seed=20261214)
            strict.setdefault(key,{})[g]=bootstrap75(gt,d)
    ci={key:{a+b:interval(ds[a]-ds[b])['percentile_95'] for a,b in DIFFS if a in ds and b in ds} for key,ds in draws.items()}
    for key in ci:
        for ab,entry in ci[key].items():
            entry['AP75']=np.quantile(strict[key][ab[0]]-strict[key][ab[1]],[.025,.975]).tolist()
    info=dict(percent=result,interval_fraction=ci,paired_draws=2000,seed=20261214,train=idsha(tr),validation=idsha(ids),evidence=evidence)
    save(env.WORK/('summary.json' if groups=='ABC' else 'reference_check.json'),info)
    return info
if __name__=='__main__':compute('C')
