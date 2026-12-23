"""Post-export scoring of the frozen model on the local 700-image annotation supplement."""
from pathlib import Path
import argparse, csv, io, sys, zipfile
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT/'src'))
from protocol import DATA,NAMES,sha,idsha,save,read,table
from metrics import pairs,match,f1,ious,confusion,report,det_result
from uncertainty import distribution,interval
from exports import read_export
LABELSHA='282e6431d745e274814ffe778b8ea465b4cf7e9ebba27d482946c30426aa3285'
OLDSHA='13bf4f3ff5e8f26596a83169488dc08e486fcf84ade3c1ffa43aec80cda8236a'
KEYS=['F1','AP50','AP75','mIoU','mean']
def reference(path,ids,shapes):
    assert sha(path)==LABELSHA
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert z.read('split_test.txt').decode('utf-8-sig').split()==ids
        assert [len([p for p in z.namelist() if p.startswith(t+'/')]) for t in ('Classification','Annotations','SegmentationClass')]==[20,700,700]
        cols=[]
        for c in NAMES:
            lines=z.read(f'Classification/{c}.txt').decode('utf-8-sig').splitlines()
            data=[row.split() for row in lines if row.strip()]
            assert [i for i,v in data]==ids
            cols.append([int(v) for i,v in data])
        y=np.array(cols,dtype=int).T
        assert y.shape==(700,20) and np.isin(y,[-1,0,1]).all()
        gt=[];masks=[];difficult=[]
        for i,(sid,(h,w)) in enumerate(zip(ids,shapes,strict=True)):
            root=ET.fromstring(z.read(f'Annotations/{sid}.xml'))
            assert root.findtext('filename')==sid+'.jpg'
            assert [int(root.findtext('size/'+k)) for k in ('height','width')]==[h,w]
            bb=[];cc=[];dd=[]
            for obj in root.findall('object'):
                x,t,r,b=[int(obj.findtext('bndbox/'+n)) for n in ('xmin','ymin','xmax','ymax')]
                assert 1<=x<=r<=w and 1<=t<=b<=h,(sid,x,t,r,b)
                bb.append([x-1,t-1,r,b]);cc.append(NAMES.index(obj.findtext('name')));dd.append(int(obj.findtext('difficult')))
            assert bb and all(v in (0,1) for v in dd)
            gt.append((np.asarray(bb,dtype=np.float64),np.array(cc,dtype=int)))
            difficult.append(np.array(dd,dtype=bool))
            with Image.open(io.BytesIO(z.read(f'SegmentationClass/{sid}.png'))) as im:
                m=np.array(im)
                assert m.shape==(h,w) and m.dtype==np.uint8 and not ((m>20)&(m!=255)).any()
                masks.append(m)
    return y,gt,masks,difficult
def image_rows(ids,y,p,gt,d,cm):
    rows=[]
    for sid,truth,guess,g,pred,m in zip(ids,y,p,gt,d,cm,strict=True):
        hits=match(pred,g)
        show=pred[:,5]>=.5
        tp=int(((hits>=0)&show).sum())
        rows.append(dict(id=sid,false_positive=','.join(NAMES[k] for k in np.flatnonzero(guess&(truth<0))),
                         false_negative=','.join(NAMES[k] for k in np.flatnonzero((~guess)&(truth>0))),
                         GT=len(g[1]),TP=tp,FP=int(show.sum()-tp),FN=len(g[1])-tp,matched_all=int((hits>=0).sum()),
                         mIoU=np.nanmean(ious(m)),valid_pixels=m.sum(),wrong_pixels=m.sum()-np.trace(m)))
    return rows
def calculate(folder,labels,baseline):
    if not __debug__:raise RuntimeError('Assertions required')
    log=read(folder/'manifest.json')
    checks=read(folder/'format_checks.json')
    assert all(checks['checks'].values()) and checks['exact_readback']
    assert sha(folder/'predictions.zip')==log['package_sha256']==checks['sha256']
    assert sha(folder/'raw.npz')==log['raw_sha256']
    assert sha(DATA/'split_test.txt')==log['split']
    assert log['weight']==sha(PROJECT/'model/VOC_ConvNeXtV2_Base.pth')==read(PROJECT/'validation/verified.json')['weight']
    assert sha(PROJECT/'recipe/policy.json')==log['policy'] and sha(PROJECT/'recipe/locked.json')==log['recipe']
    ids=(DATA/'split_test.txt').read_text('utf-8-sig').split()
    assert len(set(ids))==len(ids)==700 and idsha(ids)==log['ordered_id_sha256']
    with np.load(folder/'raw.npz',allow_pickle=False) as data:
        assert data['ids'].tolist()==ids
        shapes=[tuple(map(int,v)) for v in data['shapes']]
        floating=np.split(data['boxes'],data['counts'].cumsum()[:-1])
        prob=data['probs']
    p,d,m=read_export(folder/'predictions.zip',ids,shapes)
    assert np.array_equal(prob>=log['threshold'],p)
    y,gt,ref,diff=reference(labels,ids,shapes)
    cm=np.stack([confusion(b,a) for b,a in zip(m,ref)])
    s=report(y,p,gt,d,cm,folder)
    table(folder/'per_image.csv',image_rows(ids,y,p,gt,d,cm))
    v=read(PROJECT/'validation/scores.json')
    print('TEST',s,flush=True)
    print('GAP',[(k,round((s[k]-v[k])*100,5)) for k in KEYS],flush=True)
    extra={}
    for legacy in (False,True):
        a,b=[float(det_result(floating,gt,t,legacy)[0].mean()) for t in (.5,.75)]
        extra['legacy' if legacy else 'float_unmatched']=dict(F1=s['F1'],AP50=a,AP75=b,mIoU=s['mIoU'],mean=(s['F1']+a+s['mIoU'])/3)
    print('FLOAT',extra,flush=True)
    test_draws=distribution(y,p,gt,d,cm)
    meta=dict(labels=labels.name,labels_sha256=LABELSHA,classification_ignored=int((y==0).sum()),
              difficult_boxes_included=int(np.concatenate(diff).sum()),GT=int(sum(len(g[0]) for g in gt)),
              export_sha256=log['package_sha256'],weight=log['weight'],validation=v,test=s,
              test_minus_validation_pp={k:float((s[k]-v[k])*100) for k in KEYS},
              alternate=extra,bootstrap=interval(test_draws))
    out=[dict(model='VOC_1214',dataset='validation315',**{k:v[k] for k in KEYS}),dict(model='VOC_1214',dataset='test700',**{k:s[k] for k in KEYS})]
    save(folder/'assessment.json',meta)
    if baseline:
        assert sha(baseline)==OLDSHA
        old,od,om=read_export(baseline,ids,shapes)
        ocm=np.stack([confusion(b,a) for b,a in zip(om,ref)])
        old_s=report(y,old,gt,od,ocm)
        print('E27C-R',old_s,flush=True)
        assert abs(old_s['mean']-.83065)<.00001
        old_v=read(PROJECT/'comparison/paired.json')['before']
        out.extend([dict(model='E27C-R',dataset='validation315',**{k:old_v[k] for k in KEYS}),
                    dict(model='E27C-R',dataset='test700',**{k:old_s[k] for k in KEYS})])
        delta={k:float((s[k]-old_s[k])*100) for k in KEYS}
        old_draws=distribution(y,old,gt,od,ocm)
        meta.update(baseline_sha256=OLDSHA,E27CR=old_s,delta_vs_E27CR_pp=delta,
                    paired_vs_E27CR=interval(test_draws-old_draws))
        print('DELTA',delta,'PAIRED',meta['paired_vs_E27CR'],flush=True)
        old_cat=[f1(old,y),det_result(od,gt)[0],det_result(od,gt,.75)[0],ious(ocm.sum(0))[1:]]
        new_cat=[f1(p,y),det_result(d,gt)[0],det_result(d,gt,.75)[0],ious(cm.sum(0))[1:]]
        table(folder/'class_comparison.csv',[dict(category=c,**{f'{k}_{tag}':z for j,k in enumerate(['F1','AP50','AP75','IoU'])
            for tag,z in [('E27CR',old_cat[j][i]),('current',new_cat[j][i]),('delta_pp',100*(new_cat[j][i]-old_cat[j][i]))]}) for i,c in enumerate(NAMES)])
        sizes=np.concatenate([np.sqrt((b[:,2:]-b[:,:2]).prod(1))*512/max(shape) for (b,c),shape in zip(gt,shapes)])
        hard=np.concatenate(diff)
        groups=[('all',sizes>=0),('small',sizes<32),('medium',(sizes>=32)&(sizes<96)),('large',sizes>=96),
                ('difficult',hard),('regular',~hard)]
        coverage=[]
        for t in (.5,.75):
            a,b=[np.concatenate([np.isin(np.arange(len(g[0])),match(q,g,t)) for q,g in zip(det,gt)]) for det in [od,d]]
            for group,mask in groups:
                coverage.append(dict(group=group,IoU=t,GT=mask.sum(),old_matched=a[mask].sum(),matched=b[mask].sum(),gained=(mask&b&~a).sum(),lost=(mask&~b&a).sum()))
        table(folder/'box_coverage.csv',coverage)
    table(folder/'comparison.csv',out)
    save(folder/'assessment.json',meta)
    print('DONE',flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--dest',type=Path,default=HERE)
    q.add_argument('--labels',type=Path,default=DATA.parent/'VOC700训练集.zip')
    q.add_argument('--old',type=Path)
    a=q.parse_args()
    calculate(a.dest,a.labels,a.old)
