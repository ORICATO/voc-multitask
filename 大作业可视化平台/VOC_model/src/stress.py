"""Fixed stress checks on the reserved training fold only, after locking the recipe."""
import argparse,time
from pathlib import Path
import cv2,numpy as np,torch
from evaluate import integrity
from predict import Predictor
from protocol import WORK,idsha,save,split,targets,load,table
from metrics import report,confusion
from uncertainty import distribution,interval
def variant(x,key):
    if key=='dark':
        return np.clip(.70*x,0,255).astype(np.uint8)
    if key=='jpeg':
        ok,data=cv2.imencode('.jpg',x[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,40])
        if not ok:raise ValueError('JPEG')
        return cv2.imdecode(data,cv2.IMREAD_COLOR)[:,:,::-1].copy()
    if key=='half':
        h,w=x.shape[:2]
        return cv2.resize(cv2.resize(x,(w//2,h//2),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_LINEAR)
    if key=='clean':return x
    raise KeyError(key)
def run(weights,folder):
    info=integrity(weights);assert info['fold']==3
    fit,ids=split(3);assert info['train']==idsha(fit) and not set(fit)&set(ids)
    model=Predictor(weights,'cuda')
    labels=targets(ids)
    samples=[load(sid) for sid in ids]
    gt=[z[2:] for z in samples]
    rows=[];intervals={}
    for mode in ('clean','dark','jpeg','half'):
        t=time.monotonic();p=[];d=[];m=[]
        for x,y,*_ in samples:
            r=model.predict(variant(x,mode))
            p.append(r['present']);d.append(r['det']);m.append(confusion(r['mask'],y))
        metrics=report(labels,np.stack(p),gt,d,np.stack(m))
        print(mode,metrics,round(time.monotonic()-t,1),'s',flush=True)
        draws=distribution(labels,np.stack(p),gt,d,np.stack(m))
        if mode=='clean':base=draws
        intervals[mode]=interval(draws-base)
        rows.append(dict(mode=mode,**metrics))
    table(folder/'stress.csv',rows)
    save(folder/'stress.json',dict(sha256=info['sha256'],ids=idsha(ids),n=len(ids),paired_delta=intervals))
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path);p.add_argument('folder',type=Path)
    a=p.parse_args();run(a.path,a.folder)
