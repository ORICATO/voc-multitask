"""Independent check using inclusive VOC rectangles, direct per-class pixel counts and PR integration."""
from pathlib import Path
import io,sys,zipfile,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
from protocol import DATA,NAMES,sha,read,save
from audit_export import integrate,boxes

def verify(folder,labels):
    if not __debug__:raise RuntimeError('Assertions required')
    log=read(folder/'assessment.json')
    predfile=folder/'predictions.zip'
    assert sha(labels)==log['labels_sha256'] and sha(predfile)==log['export_sha256']
    ids=(DATA/'split_test.txt').read_text('utf-8-sig').split()
    assert len(set(ids))==len(ids)==700
    g={k:{i:[] for i in ids} for k in NAMES}
    p={k:[] for k in NAMES};f=[]
    tp,area,used=[np.zeros(21,np.int64) for _ in range(3)]
    ignored=0
    with zipfile.ZipFile(labels) as ref,zipfile.ZipFile(predfile) as pred:
        assert len(pred.namelist())==1420
        assert ref.read('split_test.txt').decode('utf-8-sig').split()==ids
        for c in NAMES:
            gt=dict(row.split() for row in ref.read(f'Classification/{c}.txt').decode('utf-8-sig').splitlines() if row.strip())
            yy=dict(row.split() for row in pred.read(f'predictions/classification/{c}_predictions.txt').decode('utf-8').splitlines())
            assert set(gt)==set(yy)==set(ids)
            positives={i for i in ids if gt[i]=='1'}
            guesses={i for i in ids if yy[i]=='1' and gt[i]!='0'}
            f.append(2*len(positives & guesses)/(len(positives)+len(guesses)))
            ignored+=sum(gt[i]=='0' for i in ids)
        for sid in ids:
            for c,b,s in boxes(ET.fromstring(ref.read(f'Annotations/{sid}.xml'))):g[c][sid].append(b)
            for c,b,s in boxes(ET.fromstring(pred.read(f'predictions/detection/{sid}.xml'))):p[c].append((float(s),sid,b))
            with Image.open(io.BytesIO(ref.read(f'SegmentationClass/{sid}.png'))) as im:y=np.array(im)
            with Image.open(io.BytesIO(pred.read(f'predictions/segmentation/{sid}.png'))) as im:m=np.array(im)
            valid=y!=255
            tp+=np.bincount(y[valid&(m==y)],minlength=21)
            area+=np.bincount(y[valid],minlength=21)
            used+=np.bincount(m[valid],minlength=21)
    a50,a75=[np.mean([integrate(g[c],p[c],t) for c in NAMES]) for t in (.5,.75)]
    union=area+used-tp
    miou=np.mean(tp[union>0]/union[union>0])
    results=dict(F1=np.mean(f),AP50=a50,AP75=a75,mIoU=miou,mean=(np.mean(f)+a50+miou)/3)
    error=max(abs(log['test'][k]-v) for k,v in results.items())
    assert error<1.e-12 and log['classification_ignored']==ignored
    assert sum(len(a) for c in g.values() for a in c.values())==log['GT']
    result=dict(sha256=sha(predfile),images=len(ids),metrics=results,max_abs_error=error,valid_pixels=int(area.sum()),
                  categories=int((union>0).sum()),classification_ignored=ignored,det_count=sum(map(len,p.values())))
    save(folder/'independent_check.json',result)
    print(result)
if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE,Path(sys.argv[2]) if len(sys.argv)>2 else DATA.parent/'VOC700训练集.zip')
