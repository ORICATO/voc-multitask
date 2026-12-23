"""Export once from the locked VOC_1214 model. No reference annotations are accessed."""
import argparse, csv, hashlib, sys, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0,str(PROJECT/'src'))
from protocol import outer, idsha, read, save, table, sha, NAMES, DATA
from predict import Predictor, DEFAULT
from evaluate import integrity
from exports import PredictionZip, read_export

WEIGHT = 'cb7b237157d49b8fdbeca5f1ee6290bcbb163f625dad5b5307075bfd0d6b0bdc'
SPLIT = '47ff7ab509e68898e04135dda7c501a9ce56c36464b22dfa13cae99de91ef5e3'

def rgb(f):
    with Image.open(f) as im:
        assert im.format=='JPEG' and im.getexif().get(274,1)==1, f
        return np.array(im.convert('RGB'))

@torch.inference_mode()
def run(dest):
    if not __debug__: raise RuntimeError('Assertions required')
    train, val = outer()
    idsfile = DATA/'split_test.txt'
    assert sha(idsfile)==SPLIT
    ids=idsfile.read_text('utf-8-sig').split()
    assert len(set(ids))==len(ids)==700
    assert not set(ids)&set(train+val)
    images=DATA/'test/test_images'
    assert {f.stem for f in images.glob('*.jpg')}==set(ids)
    meta=integrity(DEFAULT)
    assert meta['sha256']==WEIGHT==read(PROJECT/'validation/verified.json')['weight']
    assert meta['n_train']==1258 and meta['train']==idsha(train) and meta['fold']==-1
    assert meta['policy']==sha(PROJECT/'recipe/policy.json')
    assert meta['prescription']==sha(PROJECT/'recipe/locked.json')
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    app=Predictor(DEFAULT,'cuda')
    assert not app.model.training and app.pol==read(PROJECT/'recipe/policy.json') and app.side==576
    assert all(t.dtype==torch.float32 and not t.requires_grad for t in app.model.parameters())
    dest.mkdir(exist_ok=True,parents=True)
    package=dest/'predictions.zip'
    if any((dest/x).exists() for x in ('predictions.zip','manifest.json','before.json')):
        raise FileExistsError('Refusing to overwrite an existing inference run')
    config=dict(weight=WEIGHT,policy=meta['policy'],recipe=meta['prescription'],split=SPLIT,ordered_id_sha256=idsha(ids),
                images=700,train_overlap=0,val_overlap=0,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                dtype='float32',side=app.side,batch=1,threshold=app.pol['threshold'],source=sha(__file__),
                started=time.strftime('%Y-%m-%d %H:%M:%S'))
    save(dest/'before.json',config)
    print('Locked weights and code verified',config,flush=True)
    calls=[]
    def on_backbone(module,args,out):
        assert args[0].shape==(1,3,576,576) and args[0].dtype==torch.float32
        calls.append(len(args[0]))
    hook=app.model.core.backbone.register_forward_hook(on_backbone)
    start=time.monotonic()
    bundle=PredictionZip(dest/'predictions.part')
    items=[];sizes=[];times=[];inputs=[]
    try:
        for i,sid in enumerate(ids,1):
            image=images/(sid+'.jpg')
            arr=rgb(image); h,w=arr.shape[:2];sizes.append((h,w))
            inputs.append(dict(id=sid,width=w,height=h,sha256=sha(image),rgb_sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
            t=time.monotonic()
            r=app.predict(arr)
            times.append(time.monotonic()-t)
            assert len(calls)==i and r['mask'].shape==(h,w) and r['mask'].dtype==np.uint8
            assert np.all(np.isfinite(r['prob'])) and np.all((r['prob']>=0)&(r['prob']<=1.000001))
            assert np.array_equal(r['present'],r['prob']>=app.pol['threshold'])
            raw=r['float_det']
            assert np.isfinite(raw).all() and (raw[:,2:4]>raw[:,:2]).all()
            assert np.all((raw[:,4]>=0)&(raw[:,4]<20)) and np.all((raw[:,5]>=0)&(raw[:,5]<=1))
            bundle.add(sid,r);items.append(r)
            if i%100==0:print('Images',i,'time',round(time.monotonic()-start,1),'s',flush=True)
    finally:
        hook.remove()
        bundle.close()
    assert len(calls)==sum(calls)==len(items)==700
    p,d,m=read_export(dest/'predictions.part',ids,sizes)
    for r,cls,det,mask in zip(items,p,d,m,strict=True):
        assert np.array_equal(r['present'],cls) and np.array_equal(mask,r['mask'])
        assert np.array_equal(det[:,:5],r['det'][:,:5]) and np.allclose(det[:,5],r['det'][:,5],atol=5.1e-13,rtol=0.)
    with zipfile.ZipFile(dest/'predictions.part') as z:
        assert len(z.namelist())==1420 and z.testzip() is None
    assert sha(DEFAULT)==WEIGHT and sha(idsfile)==SPLIT
    probs=np.stack([r['prob'] for r in items])
    np.savez_compressed(dest/'raw.npz',ids=ids,probs=probs,shapes=sizes,counts=[len(r['float_det']) for r in items],
                        boxes=np.concatenate([r['float_det'] for r in items]))
    table(dest/'class_probabilities.csv',[dict(id=sid,**dict(zip(NAMES,prob))) for sid,prob in zip(ids,probs)])
    table(dest/'image_checksums.csv',inputs)
    (dest/'predictions.part').rename(package)
    elapsed=time.monotonic()-start
    config.update(backbone_calls=len(calls),backbone_images=sum(calls),entries=1420,roundtrip=True,seconds=elapsed,
                  median_ms=float(1000*np.median(times[1:])),peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                  boxes=sum(map(len,d)),boxes_above_05=sum(int((v[:,5]>=.5).sum()) for v in d),positive_entries=int(p.sum()),
                  raw_sha256=sha(dest/'raw.npz'),package_sha256=sha(package),input_manifest=sha(dest/'image_checksums.csv'),
                  unique_rgb=len({r['rgb_sha256'] for r in inputs}),finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    save(dest/'manifest.json',config)
    print('EXPORTED',config,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dest',type=Path,default=HERE)
    run(parser.parse_args().dest)
