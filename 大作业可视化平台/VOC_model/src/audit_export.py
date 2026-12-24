"""Independent implementation of three metrics from a saved course-format prediction archive."""
from pathlib import Path
import argparse,io,zipfile,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from protocol import outer,split,TV,NAMES,sha,idsha,save,read
def iou(a,b):
    def area(x):
        return max(0,x[2]-x[0]+1)*max(0,x[3]-x[1]+1)
    overlap=area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
    return overlap/(area(a)+area(b)-overlap)
def boxes(xml):
    for obj in xml.findall('object'):
        name=obj.findtext('name')
        rect=tuple(int(obj.findtext('bndbox/'+axis)) for axis in ['xmin','ymin','xmax','ymax'])
        yield name,rect,obj.findtext('confidence')
def integrate(g,p,cutoff):
    locked={sid:set() for sid in g}
    hit=[]
    for score,sid,box in sorted(p,key=lambda z:-z[0]):
        ids=[j for j in range(len(g[sid])) if j not in locked[sid]]
        if ids:
            j=max(ids,key=lambda i:iou(box,g[sid][i]))
            if iou(box,g[sid][j])>=cutoff:
                locked[sid].add(j);hit.append(1);continue
        hit.append(0)
    total=sum(map(len,g.values()))
    tp=np.cumsum(hit)
    rec=np.r_[0.,tp/total,1.]
    prec=np.r_[0.,tp/np.arange(1,len(hit)+1),0.]
    for j in range(len(prec)-2,-1,-1):prec[j]=max(prec[j],prec[j+1])
    return np.dot(np.diff(rec),prec[1:])
def audit(folder):
    meta=read(folder/'verified.json')
    zpath=folder/'predictions.zip'
    ids=outer()[1] if meta['split']=='validation' else split(3)[1]
    assert idsha(ids)==meta['ids'] and sha(zpath)==meta['export_sha256']
    f=[];g={n:{sid:[] for sid in ids} for n in NAMES};p={n:[] for n in NAMES}
    tp=np.zeros(21,dtype=np.int64);pos=tp.copy();guess=tp.copy()
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        for n in NAMES:
            gt=dict(row.split() for row in (TV/'trainval_classification'/f'{n}_trainval.txt').read_text('utf-8-sig').splitlines() if row.strip())
            rows=z.read(f'predictions/classification/{n}_predictions.txt').decode('utf8').splitlines()
            a=b=c=0
            for sid,row in zip(ids,rows,strict=True):
                assert row in (sid+'  1',sid+' -1')
                yes=row==sid+'  1'
                if gt[sid]=='0':continue
                if yes and gt[sid]=='1':a+=1
                elif yes:b+=1
                elif gt[sid]=='1':c+=1
            f.append(2*a/max(1,2*a+b+c))
        for sid in ids:
            gt=ET.parse(TV/'trainval_annotations'/(sid+'.xml')).getroot()
            pred=ET.fromstring(z.read(f'predictions/detection/{sid}.xml'))
            for n,b,_ in boxes(gt):g[n][sid].append(b)
            for n,b,s in boxes(pred):p[n].append((float(s),sid,b))
            with Image.open(TV/'trainval_segmentations'/(sid+'.png')) as im:t=np.array(im)
            with Image.open(io.BytesIO(z.read(f'predictions/segmentation/{sid}.png'))) as im:r=np.array(im)
            keep=t!=255
            tp+=np.bincount(r[keep&(t==r)],minlength=21)
            pos+=np.bincount(t[keep],minlength=21)
            guess+=np.bincount(r[keep],minlength=21)
    a50=np.mean([integrate(g[n],p[n],.5) for n in NAMES])
    a75=np.mean([integrate(g[n],p[n],.75) for n in NAMES])
    union=pos+guess-tp
    miou=(tp[union>0]/union[union>0]).mean()
    s=dict(F1=np.mean(f),AP50=a50,AP75=a75,mIoU=miou,mean=(np.mean(f)+a50+miou)/3)
    expected=read(folder/'scores.json')
    delta=max(abs(expected[k]-v) for k,v in s.items())
    assert delta<1e-12
    save(folder/'independent_check.json',dict(archive=sha(zpath),images=len(ids),metrics=s,max_abs_error=delta))
    print(folder,s,'max error',delta)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    audit(parser.parse_args().folder)
