"""Score immutable ZIPs and independently check the on-disk results."""
from export_test import BASE, ARCH, VAL, LOCK, MODES, KEYS, DATA, image_rows
import sys, csv
import numpy as np
from protocol import read,save,sha,idsha,table
from metrics import confusion,report
from exports import read_export
from uncertainty import distribution,interval
sys.path.insert(0,str(ARCH))
from score700 import reference, image_rows as per_image, LABELSHA
from audit700 import verify

NAMES={'A':'无随机增强','B':'基础增强','C':'完整增强'}
OUT={'full':'完整模型','native':'基础三头'}
METRIC_NAMES=['Macro-F1','mAP50','mAP75','mIoU','三项均值']

def main():
    exports=read(BASE/'exported.json')
    before=read(BASE/'before.json')
    entries=image_rows()
    ids=[r['id'] for r in entries]
    shapes=[(int(r['height']),int(r['width'])) for r in entries]
    assert len(set(ids))==700 and idsha(ids)==before['split']==LOCK['ordered_id_sha256']
    assert sha(ARCH/'image_checksums.csv')==before['images_sha256']
    for g in NAMES:
        assert sha(BASE/g/'manifest.json')==exports[g]
        m=read(BASE/g/'manifest.json')
        assert m['weight']==before['weights'][g]==VAL['evidence'][g]['weight']
        assert m['backbone_calls']==700 and m['split']==before['split'] and m['policy']==LOCK['policy']
        for k in MODES:assert sha(BASE/g/k/'predictions.zip')==m['predictions'][k]
    labels=DATA.parent/'VOC700训练集.zip'
    y,gt,masks,diff=reference(labels,ids,shapes)
    n_gt=sum(len(g[1]) for g in gt)
    assert n_gt==1805 and int((y==0).sum())==77 and int(np.concatenate(diff).sum())==256
    result={k:{} for k in OUT}
    for k in OUT:
        for g in NAMES:
            loc=BASE/g/k
            pred=loc/'predictions.zip'
            p,d,ms=read_export(pred,ids,shapes)
            cm=np.stack([confusion(b,a) for b,a in zip(ms,masks,strict=True)])
            assert cm.sum()==118136994
            s=report(y,p,gt,d,cm,loc)
            table(loc/'per_image.csv',per_image(ids,y,p,gt,d,cm))
            save(loc/'assessment.json',dict(weight=before['weights'][g],labels_sha256=LABELSHA,
                export_sha256=sha(pred),test=s,classification_ignored=int((y==0).sum()),GT=n_gt,
                difficult_boxes_included=int(np.concatenate(diff).sum()),ids=idsha(ids)))
            result[k][g]=np.array([s[n]*100 for n in KEYS])
            if g=='C' and k=='full':
                original=read(ARCH/'scores.json')
                assert max(abs(original[n]-s[n]) for n in KEYS)<1e-12
            print(k,g,' '.join(f'{v:.4f}' for v in result[k][g]),flush=True)
            del ms,cm
    for g in NAMES:
        for k in OUT:verify(BASE/g/k,labels)
    rows=[];gaps=[]
    for k,name in OUT.items():
        scores=result[k]
        for g,title in NAMES.items():
            r=scores[g]
            rows.append({'测试图数':700,'输出':name,'组别或对照':g+' '+title,'单位':'%',**dict(zip(METRIC_NAMES,[f'{x:.4f}' for x in r]))})
            val=np.array(VAL['percent'][k][g])
            gaps.append({'输出':name,'组别':g+' '+title,'验证315均值(%)':f'{val[-1]:.4f}','测试700均值(%)':f'{r[-1]:.4f}',
                **{n+' 测试减验证(百分点)':f'{v:+.4f}' for n,v in zip(METRIC_NAMES,r-val)}})
        for a,b in ('BA','CB','CA'):
            rows.append({'测试图数':700,'输出':name,'组别或对照':a+' − '+b,'单位':'百分点',
                     **dict(zip(METRIC_NAMES,[f'{x:+.4f}' for x in scores[a]-scores[b]]))})
    table(BASE/'测试集成绩.csv',rows)
    table(BASE/'验证与测试对比.csv',gaps)
    save(BASE/'scores.json',dict(keys=KEYS,percent=result,images=700,ground_truth_boxes=n_gt,labels_sha256=LABELSHA,independent_checks=6))
    print('All scores verified',flush=True)

if __name__=='__main__':main()
