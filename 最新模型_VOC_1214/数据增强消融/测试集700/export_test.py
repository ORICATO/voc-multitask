"""Export missing predictions without reading the test annotation supplement.
C full is the previous frozen archive. A, B and C native use the matching core weights.
"""
import csv, hashlib, sys, time, zipfile, shutil
from pathlib import Path
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
import env
from protocol import outer,DATA,read,sha,idsha,save,paths
from exports import PredictionZip,read_export
ARCH=env.REF/'test700'
VAL=read(BASE.parent/'runs/summary.json')
LOCK=read(ARCH/'manifest.json')
MODES=('native','full')
KEYS=['F1','AP50','AP75','mIoU','mean']

def image_rows():
    p=ARCH/'image_checksums.csv'
    assert sha(p)==LOCK['input_manifest']
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def inputs_check():
    a,b=outer()
    idsfile=DATA/'split_test.txt'
    ids=idsfile.read_text('utf-8-sig').split()
    assert len(set(ids))==len(ids)==700 and not set(ids)&set(a+b)
    assert sha(idsfile)==LOCK['split'] and idsha(ids)==LOCK['ordered_id_sha256']
    entries=image_rows()
    assert [r['id'] for r in entries]==ids
    assert {f.stem for f in (DATA/'test/test_images').glob('*.jpg')}==set(ids)
    assert idsha(a)==VAL['train'] and idsha(b)==VAL['validation']
    with (env.REF/'splits/train_audit.csv').open(encoding='utf-8-sig') as f:
        fit={r['rgb_sha256'] for r in csv.DictReader(f)}
    for sid in b:
        with Image.open(paths(sid)[0]) as im:
            fit.add(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
    images=[]
    for r in entries:
        file=DATA/'test/test_images'/(r['id']+'.jpg')
        assert sha(file)==r['sha256']
        with Image.open(file) as im:
            arr=np.array(im.convert('RGB'))
        assert arr.shape[:2]==(int(r['height']),int(r['width']))
        assert hashlib.sha256(arr.tobytes()).hexdigest()==r['rgb_sha256']
        images.append(arr)
    unique={r['rgb_sha256'] for r in entries}
    assert len(unique)==700 and not unique&fit
    return ids,images

def main():
    import torch
    from predict import Predictor,DEFAULT
    from evaluate import integrity
    from infer import inputs,native,finish
    from segment import final_prediction
    from unified import numpy_record
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(4)
    ids,images=inputs_check()
    shapes=[img.shape[:2] for img in images]
    assert sha(ARCH/'predictions.zip')==LOCK['package_sha256']
    assert sha(env.REF/'recipe/policy.json')==LOCK['policy']
    assert sha(env.REF/'recipe/locked.json')==LOCK['recipe']
    common=dict(n=700,split=idsha(ids),train=VAL['train'],validation=VAL['validation'],
                duplicate_rgb=0,overlap_trainval=0,images_sha256=LOCK['input_manifest'],
                policy=LOCK['policy'],side=576,batch=1,dtype='float32',native_threshold=.5,full_threshold=.62,
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),exporter=sha(__file__))
    weights={g:BASE.parent/'runs'/g/(g+'.pth') if g!='C' else DEFAULT for g in 'ABC'}
    for g,path in weights.items():
        meta=integrity(path)
        assert meta['sha256']==VAL['evidence'][g]['weight']
        assert meta['n_train']==1258 and meta['fold']==-1 and meta['train']==common['train']
        assert meta['policy']==LOCK['policy']==VAL['evidence'][g]['policy']
        recipe=env.REF/'recipe' if g=='C' else path.parent/'recipe'
        assert meta['prescription']==sha(recipe/'locked.json')
        if g=='C':assert meta['sha256']==LOCK['weight']
    print('All 700 test JPEGs, splits, inference sources, weights and policies verified.',flush=True)
    save(BASE/'before.json',dict(common,weights={g:VAL['evidence'][g]['weight'] for g in 'ABC'}))
    with torch.inference_mode():
        for g,path in weights.items():
            dest=BASE/g
            if (dest/'manifest.json').exists():
                info=read(dest/'manifest.json')
                assert info['weight']==VAL['evidence'][g]['weight'] and info['split']==common['split']
                assert all(sha(dest/k/'predictions.zip')==info['predictions'][k] for k in MODES)
                continue
            folder=BASE/('export_'+g+'_'+str(time.time_ns()))
            for k in MODES:(folder/k).mkdir(parents=True)
            app=Predictor(path,'cuda')
            assert app.side==576 and app.pol==read(env.REF/'recipe/policy.json')
            assert not app.model.training and app.pol['threshold']==.62
            assert all(p.dtype==torch.float32 and not p.requires_grad for p in app.model.parameters())
            calls=[];cache={}
            app.model.core.backbone.register_forward_hook(lambda m,x,z:calls.append(len(x[0])))
            def hook(m,args,out):cache['out']=out[0]
            app.model.core.register_forward_hook(hook)
            if g=='C':
                shutil.copyfile(ARCH/'predictions.zip',folder/'full/predictions.zip')
            active=['native'] if g=='C' else MODES
            exports={k:PredictionZip(folder/k/'predictions.zip') for k in active}
            checks={k:[] for k in active}
            start=time.monotonic()
            for i,(sid,img) in enumerate(zip(ids,images,strict=True),1):
                x,v,geo=inputs([img],app.side,'cuda')
                assert x.shape==(1,3,576,576) and x.dtype==torch.float32
                if g=='C':app.model.core(x,v,return_features=True)
                else:
                    out=app.model(x,v,geo)
                    cache['full']=final_prediction(numpy_record(out[0]),app.pol,app.device)
                cache['native']=finish(native(cache.pop('out'),0,geo[0]),'native')
                for k,writer in exports.items():
                    r=cache.pop(k)
                    assert np.isfinite(r['prob']).all() and np.isfinite(r['det']).all()
                    assert np.array_equal(r['prob']>=common[k+'_threshold'],r['present'])
                    writer.add(sid,r)
                    checks[k].append((r['present'],r['det'],hashlib.sha256(r['mask'].tobytes()).digest()))
                if i%100==0:print(g,i,round(time.monotonic()-start,1),'s',flush=True)
            for w in exports.values():w.close()
            assert calls==[1]*700
            for k in MODES:
                pkg=folder/k/'predictions.zip'
                with zipfile.ZipFile(pkg) as z:assert len(z.namelist())==1420 and z.testzip() is None
                p,d,ms=read_export(pkg,ids,shapes)
                if k in active:
                    for (cls,det,h),q,boxes,mask in zip(checks[k],p,d,ms,strict=True):
                        assert np.array_equal(cls,q) and h==hashlib.sha256(mask.tobytes()).digest()
                        assert np.array_equal(det[:,:5],boxes[:,:5]) and np.allclose(det[:,5],boxes[:,5],atol=5.1e-13,rtol=0.)
                else:assert sha(pkg)==LOCK['package_sha256']
            save(folder/'manifest.json',dict(common,group=g,weight=VAL['evidence'][g]['weight'],
                  backbone_calls=len(calls),new_outputs=list(active),reused_full=(g=='C'),
                  predictions={k:sha(folder/k/'predictions.zip') for k in MODES},seconds=time.monotonic()-start))
            folder.rename(dest)
            del app,checks
            print('Verified',g,flush=True)
    save(BASE/'exported.json',{g:sha(BASE/g/'manifest.json') for g in 'ABC'})
if __name__=='__main__':main()
