"""Score the fixed model on either internal confirmation or the original 315; do not select here."""
import argparse,time,hashlib
from pathlib import Path
import numpy as np
import torch
from protocol import ROOT,WORK,sha,idsha,save,read,split,outer,targets,load,table,NAMES
from pack import source
from predict import Predictor,DEFAULT
from exports import PredictionZip,read_export
from infer import inputs,native,finish
from unified import numpy_record
from segment import final_prediction
from metrics import confusion,report,det_result,match,ious
from uncertainty import distribution,interval

def summarize_images(ids,truth,p,gt,det,mats,folder):
    rows=[]
    for sid,y,h,g,b,m in zip(ids,truth,p,gt,det,mats):
        best=match(b,g)
        show=b[:,5]>=.5
        tp=int((show&(best>=0)).sum());fp=int(show.sum()-tp)
        misses=[NAMES[c] for c in np.flatnonzero((~h)&(y==1))]
        extra=[NAMES[c] for c in np.flatnonzero(h&(y==-1))]
        rows.append(dict(id=sid,false_positive=','.join(extra),false_negative=','.join(misses),GT=len(g[1]),TP=tp,FP=fp,FN=len(g[1])-tp,
                         mIoU=np.nanmean(ious(m)),valid_pixels=m.sum(),wrong_pixels=m.sum()-np.trace(m)))
    table(folder/'per_image.csv',rows)
def integrity(path):
    meta=read(path.with_suffix('.json'))
    if meta['sha256']!=sha(path) or meta['code']!=source():raise ValueError('Weight or source fingerprint changed')
    return meta
@torch.inference_mode()
def run(path,folder,mode,batch=1,device='cuda'):
    assert mode in ('review','validation')
    lock=integrity(path)
    fold={'review':3,'validation':-1}[mode]
    train,held=split(fold)
    assert lock['fold']==fold and idsha(train)==lock['train'] and lock['n_train']==len(train)
    ids=outer()[1] if mode=='validation' else held
    assert not set(train).intersection(ids)
    folder.mkdir(exist_ok=False,parents=True)
    save(folder/'before.json',dict(sha256=lock['sha256'],ids=idsha(ids),split=mode,n=len(ids),device=device,batch=batch,
                                 wall=time.strftime('%Y-%m-%d %H:%M:%S')))
    model=Predictor(path,device)
    truth=targets(ids)
    calls=[];cache={}
    def remember(m,args,out):cache['raw']=out
    handle=model.model.core.backbone.register_forward_hook(lambda m,inps,z:calls.append(len(inps[0])))
    capture=model.model.core.register_forward_hook(remember)
    detfile=folder/'predictions.zip'
    export=PredictionZip(detfile)
    raw_p=[];raw_det=[];raw_mat=[];gt=[];shapes=[];masks=[];probs=[];fd=[];online=[];rgbhash=[]
    t=time.monotonic();timing=[]
    for k in range(0,len(ids),batch):
        keys=ids[k:k+batch]
        samples=[load(sid) for sid in keys]
        t0=time.monotonic()
        x,v,g=inputs([s[0] for s in samples],model.side,device)
        raw=model.model(x,v,g)
        rows=[final_prediction(numpy_record(r),model.pol,device) for r in raw]
        timing.append((time.monotonic()-t0)/len(keys))
        for i,(sid,p,(im,m,b,c)) in enumerate(zip(keys,rows,samples)):
            rgbhash.append(hashlib.sha256(im.tobytes()).hexdigest())
            core=finish(native(cache['raw'][0],i,g[i]),'native')
            raw_p.append(core['present']);raw_det.append(core['det']);raw_mat.append(confusion(core['mask'],m))
            assert p['mask'].shape==m.shape
            export.add(sid,p)
            shapes.append(m.shape);gt.append((b,c));masks.append(m)
            probs.append(p['prob']);fd.append(p['float_det']);online.append(p)
        del cache['raw']
        if k%50==0:print(mode,k+len(keys),round(time.monotonic()-t,2),'s',flush=True)
    export.close();handle.remove();capture.remove()
    assert sum(calls)==len(ids) and len(calls)==(len(ids)+batch-1)//batch
    present,dets,seg=read_export(detfile,ids,shapes)
    for p,r,d,m in zip(online,present,dets,seg,strict=True):
        assert np.array_equal(p['present'],r) and np.array_equal(p['mask'],m)
        assert np.array_equal(p['det'][:,:5],d[:,:5]) and np.allclose(p['det'][:,5],d[:,5],atol=5.1e-13,rtol=0.)
    mats=np.stack([confusion(m,g) for m,g in zip(seg,masks)])
    stats=report(truth,present,gt,dets,mats,folder)
    core_stats=report(truth,np.stack(raw_p),gt,raw_det,np.stack(raw_mat),folder/'native')
    summarize_images(ids,truth,present,gt,dets,mats,folder)
    table(folder/'class_probabilities.csv',[dict(id=sid,**dict(zip(NAMES,p))) for sid,p in zip(ids,probs)])
    extras={}
    for legacy in (False,True):
        name='legacy' if legacy else 'float_unmatched'
        ap50=det_result(fd,gt,.5,legacy)[0].mean()
        ap75=det_result(fd,gt,.75,legacy)[0].mean()
        extras[name]=dict(AP50=ap50,AP75=ap75,mean=(ap50+stats['F1']+stats['mIoU'])/3)
    print(mode,[(k,round(float(stats[k])*100,4)) for k in ('F1','AP50','AP75','mIoU','mean')],flush=True)
    d=distribution(truth,present,gt,dets,mats)
    n=distribution(truth,np.stack(raw_p),gt,raw_det,np.stack(raw_mat))
    extras.update(bootstrap=interval(d),paired_vs_native=interval(d-n))
    save(folder/'diagnostics.json',extras)
    import csv
    with (ROOT/'splits'/'train_audit.csv').open(encoding='utf-8-sig') as f:
        train_rgb={x['rgb_sha256'] for x in csv.DictReader(f) if x['id'] in set(train)}
    save(folder/'verified.json',dict(split=mode,images=len(ids),unique_rgb=len(set(rgbhash)),same_rgb_as_train=len(set(rgbhash)&train_rgb),
          ids=idsha(ids),weight=lock['sha256'],export_sha256=sha(detfile),export_entries=2*len(ids)+20,
          backbone_calls=len(calls),backbone_images=sum(calls),roundtrip=True,seconds=time.monotonic()-t,
          median_ms_per_image=1000*np.median(timing[1:]),p95_ms_per_image=1000*np.quantile(timing[1:],.95),
          cuda_peak_GiB=torch.cuda.max_memory_allocated()/2**30 if device=='cuda' else None))
    print('Verified',mode,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['review','validation']);p.add_argument('folder',type=Path)
    p.add_argument('--path',type=Path,default=DEFAULT);p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=1)
    a=p.parse_args()
    run(a.path,a.folder,a.mode,a.batch,a.device)
