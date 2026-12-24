"""Cache held-out training-fold outputs. Never reads the official validation images."""
import argparse,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from protocol import WORK,idsha,read,sha,split,save,load,targets
from unified import construct,numpy_record
from infer import inputs
from segment import final_prediction
from policy import BASE_RULE
from metrics import confusion,report,det_result

@torch.inference_mode()
def extract(folder,epoch,re,side,ids,samples,info,a):
    model=construct(folder,epoch,re,info['args']['width'],name=a.name)
    path=folder/a.name/(f'cache_{re:02d}_{side}'+('_bf16' if a.bf16 else ''))
    path.mkdir(exist_ok=True,parents=True)
    truth=targets(ids)
    preds=[];det=[];mat=[];gt=[]
    print(folder.name,path.name,len(ids),'images',flush=True)
    t=time.monotonic();calls=[]
    hook=model.core.backbone.register_forward_hook(lambda m,inps,z:calls.append(len(inps[0])))
    for k in range(0,len(ids),a.batch):
        group=samples[k:k+a.batch]
        x,v,g=inputs([s[0] for s in group],side,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.bf16):
            raw=model(x,v,g)
        for i,rec in enumerate(raw):
            r=numpy_record(rec)
            key=ids[k+i]
            rule=dict(BASE_RULE,bias=.1,mask=1.5,penalty=1.5)
            z=final_prediction(r,rule)
            preds.append(z['present']);det.append(z['det'])
            mat.append(confusion(z['mask'],group[i][1]));gt.append(group[i][2:])
            for item in ('seg','aux','lm'):r[item]=r[item].astype(np.float16)
            np.savez(path/f'{key}.npz',**r)
    hook.remove()
    assert sum(calls)==len(ids) and len(calls)==(len(ids)+a.batch-1)//a.batch
    stats=report(truth,np.stack(preds),gt,det,np.stack(mat),path/'base')
    stats.update(images=idsha(ids),n_calls=len(calls),fold=info['args']['fold'],core=sha(folder/f'ema_{epoch:02d}.pt'),
                 extra=sha(folder/a.name/f'ema_{re:02d}.pt'),side=side,seconds=time.monotonic()-t)
    save(path/'meta.json',stats)
    print(path.name,'F1 AP50 AP75 mIoU avg',*(round(100*stats[k],3) for k in ('F1','AP50','AP75','mIoU','mean')),round(stats['seconds'],1),'s',flush=True)
def main(a):
    torch.set_num_threads(3)
    folder=WORK/a.run;info=read(folder/'config.json')
    fit,ids=split(info['args']['fold'])
    reg=read(folder/a.name/'config.json')
    assert info['args']['fold'] in (0,1,2), 'Development only'
    assert reg['fit']==idsha(fit)==info['train_hash'] and idsha(ids)==info['held_hash'] and not set(fit)&set(ids)
    with ThreadPoolExecutor(max_workers=4) as pool:samples=list(pool.map(load,ids))
    for re in a.epochs:
        for side in a.sides:extract(folder,reg['args']['epoch'],re,side,ids,samples,info,a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('--name',default='regions');p.add_argument('--epochs',type=int,nargs='+',default=[30])
    p.add_argument('--sides',type=int,nargs='+',default=[576]);p.add_argument('--batch',type=int,default=3)
    p.add_argument('--bf16',action='store_true')
    main(p.parse_args())
