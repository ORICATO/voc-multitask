"""Evaluate a training-fold checkpoint only. Dry run on a small training fold is supported."""
import argparse,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from protocol import WORK,ROOT,split,idsha,load,targets,read,sha,save,table
from infer import inputs,new_net,native,finish,max_class
from metrics import confusion,report,f1,det_result

@torch.inference_mode()
def measure(folder,ids,samples,side,epoch,a,weights):
    info=read(folder/'config.json')
    net=new_net(weights,'cuda',info['args']['width'])
    gt=[z[2:] for z in samples];labels=targets(ids)
    rows={k:[] for k in ('native','joint')}
    cache=[];t=time.monotonic()
    count=[]
    def on_call(*args):count.append(len(args[1][0]))
    hook=net.backbone.register_forward_hook(on_call)
    for k in range(0,len(ids),a.batch):
        batch=samples[k:k+a.batch]
        x,v,g=inputs([s[0] for s in batch],side,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not a.fp32):
            out=net(x,v)
        for i,geo in enumerate(g):
            raw=native(out,i,geo)
            d=raw['d'];c=raw['c'];u=raw['support']
            cache.append(torch.stack([raw['g'],raw['l'],max_class(d,c),max_class(d*(u/.25).clamp(0,1).sqrt(),c),raw['peak'],raw['mass']]).cpu().numpy())
            for mode in rows:
                r=finish(raw,mode)
                rows[mode].append((r['present'],r['det'],confusion(r['mask'],batch[i][1]),r['float_det']))
    hook.remove()
    assert sum(count)==len(ids) and len(count)==(len(ids)+a.batch-1)//a.batch
    name=('fp32_' if a.fp32 else '')+f'e{epoch:02d}_{side}'
    if a.limit:name+='_'+str(a.limit)
    path=folder/'screen'/name;path.mkdir(parents=True,exist_ok=True)
    stats={}
    for mode,data in rows.items():
        p,pred,mats,floatdet=zip(*data)
        metrics=report(labels,np.stack(p),gt,pred,np.stack(mats),path/mode)
        metrics.update(float_AP50=det_result(floatdet,gt)[0].mean())
        stats[mode]=metrics
        print(folder.name,name,mode,'F1 AP50 AP75 mIoU avg',*(round(100*metrics[k],3) for k in ['F1','AP50','AP75','mIoU','mean']),flush=True)
    cache=np.stack(cache)
    np.savez(path/'evidence.npz',features=cache,y=labels,ids=np.array(ids))
    stats['aux_F1']={key:f1(cache[:,i]>.5,labels).mean() for i,key in enumerate(['global','local','det','supported','peak'])}
    stats.update(images=sum(count),backbone_calls=len(count),seconds=time.monotonic()-t,sha256=sha(weights),peak=torch.cuda.max_memory_allocated())
    save(path/'summary.json',stats)
    print('s',round(stats['seconds'],1),'aux F1',[round(v,3) for v in stats['aux_F1'].values()],flush=True)
def screen(a):
    torch.set_num_threads(2)
    folder=WORK/a.run;info=read(folder/'config.json')
    fit,ids=split(info['args']['fold'])
    assert len(ids)>0 and info['train_hash']==idsha(fit) and idsha(ids)==info['held_hash'] and not set(fit)&set(ids)
    if a.limit:ids=ids[:a.limit]
    with ThreadPoolExecutor(max_workers=4) as pool:samples=list(pool.map(load,ids))
    for ep in a.epochs:
        weights=folder/f'ema_{ep:02d}.pt'
        if a.wait:
            now=time.monotonic()
            while not weights.exists():
                if time.monotonic()-now>2400:raise TimeoutError(weights)
                time.sleep(8)
        for side in a.sides:measure(folder,ids,samples,side,ep,a,weights)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('--epochs',type=int,nargs='+',required=True)
    p.add_argument('--sides',type=int,nargs='+',default=[576]);p.add_argument('--batch',type=int,default=2)
    p.add_argument('--limit',type=int);p.add_argument('--fp32',action='store_true');p.add_argument('--wait',action='store_true')
    screen(p.parse_args())
