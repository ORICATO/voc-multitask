"""Assemble the locked recipe and export both outputs of the same forward pass."""
import env
import sys,shutil,time
import torch,numpy as np
from augment import spec
from protocol import outer,idsha,load,targets,sha,read,save
from predict import Predictor
from evaluate import integrity,summarize_images
from pack import assemble
from infer import inputs,finish,native
from unified import numpy_record
from segment import final_prediction
from exports import PredictionZip,read_export
from metrics import confusion,report

def verify_training(group):
    folder=env.WORK/group
    mode=env.MODES[group]
    main=read(folder/'config.json')
    reg=read(folder/'regions/config.json')
    assert main['init_state']==read(env.ARCH/'config.json')['init_state']
    assert reg['source']==sha(env.BASE/'refine.py')
    for f,h in main['training_files'].items():
        assert sha(env.BASE/f)==h
    assert main['args']==dict(spec(mode)['core'],run=group,fold=-1)
    assert reg['args']==dict(spec(mode)['extra'],run=group)
    assert read(folder/'complete.json')['optimizer_steps']==4200
    assert read(folder/'regions/complete.json')['steps']==6300
    assert reg['init']==sha(folder/'ema_30.pt')
    recipe=folder/'recipe'
    recipe.mkdir(exist_ok=True)
    save(recipe/'locked.json',spec(mode))
    shutil.copyfile(env.REF/'recipe/policy.json',recipe/'policy.json')
    model=folder/(group+'.pth')
    if not model.exists():
        assemble(group,recipe,model)
    meta=integrity(model)
    assert meta['core_checkpoint']==reg['init'] and meta['region_checkpoint']==sha(folder/'regions/ema_30.pt')
    assert meta['prescription']==sha(recipe/'locked.json') and meta['policy']==sha(recipe/'policy.json')
    return model

@torch.inference_mode()
def score(group):
    torch.set_num_threads(4)
    model=verify_training(group)
    lock=integrity(model)
    train,ids=outer()
    assert idsha(train)==lock['train'] and not set(train)&set(ids)
    folder=model.parent/'validation'
    if (folder/'verified.json').is_file():return
    temp=model.parent/('eval_'+str(time.time_ns()))
    (temp/'native').mkdir(parents=True)
    save(temp/'before.json',dict(ids=idsha(ids),weight=lock['sha256'],policy=lock['policy'],batch=1,side=576))
    net=Predictor(model,'cuda')
    assert net.side==576 and net.pol==read(env.REF/'recipe/policy.json')
    calls=[];cache={}
    def hook(m,args,out):cache['out']=out[0]
    net.model.core.register_forward_hook(hook)
    net.model.core.backbone.register_forward_hook(lambda m,x,z:calls.append(len(x[0])))
    exports={key:PredictionZip(temp/key/'predictions.zip') for key in ('native','')}
    truth=targets(ids)
    gt=[];masks=[];start=time.monotonic()
    for i,sid in enumerate(ids):
        im,m,b,c=load(sid)
        gt.append((b,c));masks.append(m)
        x,v,g=inputs([im],net.side,'cuda')
        raw=net.model(x,v,g)
        exports[''].add(sid,final_prediction(numpy_record(raw[0]),net.pol,net.device))
        exports['native'].add(sid,finish(native(cache.pop('out'),0,g[0]),'native'))
        if i%50==0:print(group,i+1,round(time.monotonic()-start,1),flush=True)
    assert calls==[1]*315
    for key,writer in exports.items():
        writer.close()
        loc=temp/key
        zipfile=loc/'predictions.zip'
        p,det,seg=read_export(zipfile,ids,[m.shape for m in masks])
        mats=np.stack([confusion(a,b) for a,b in zip(seg,masks,strict=True)])
        scores=report(truth,p,gt,det,mats,loc)
        summarize_images(ids,truth,p,gt,det,mats,loc)
        save(loc/'verified.json',dict(split='validation',images=len(ids),ids=idsha(ids),weight=lock['sha256'],
              export_sha256=sha(zipfile),backbone_calls=len(calls),read_back=True))
        print(group,key or 'full',scores['mean'])
    temp.rename(folder)
if __name__=='__main__':score(sys.argv[1])
