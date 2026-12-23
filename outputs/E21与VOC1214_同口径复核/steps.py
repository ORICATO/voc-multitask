"""在 512 输入下复核两个预先指定的 EMA 检查点，避免用验证分数选择轮次。"""
from compare import (ROOT, OUT, NEW, E21, OLD, Predictor, DEFAULT, torch, np,
                     idsha, sha, read, save, load, targets, outer, infer_new,
                     report, archive, table, det_result)
from metrics import match
from pathlib import Path
import math


def present_targets(predictions,gt,t):
    found = []
    for p,g in zip(predictions,gt,strict=True):
        ids=match(p,g,t)
        result=np.zeros(len(g[1]),bool)
        result[ids[ids>=0]]=True
        found.extend(result)
    return np.array(found)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    tr,ids=outer()
    samples=[load(i) for i in ids]
    folder=ROOT / 'tmp' / 'voc1214' / 'Full'
    spec=read(folder/'config.json')
    assert spec['train_hash']==idsha(tr)
    assert spec['args']==read(NEW/'experiments/training/Full/config.json')['args']
    # E21 uses both drop_last flags; VOC_1214 accumulates 3 batches and handles a possible final remainder.
    old_steps=(len(tr)//4//4)*21
    new_epoch=math.ceil(spec['steps_per_epoch']/spec['args']['accum'])
    assert (old_steps,new_epoch)==(1638,105)
    early=min(range(5,41,5),key=lambda e:abs(e*new_epoch-old_steps))
    approved=read(NEW/'recipe/locked.json')['epoch']
    assert (early,approved)==(15,30)
    y=targets(ids)
    gt=[(b,c) for _,_,b,c in samples]
    assert sha(DEFAULT)==read(NEW/'validation'/'verified.json')['weight']
    assert sha(E21)==read(OUT/'checks.json')['E21']
    net=Predictor()
    ref=archive('J',ids,samples)
    meta={'train_hash':idsha(tr),'val_hash':idsha(ids),'models':{}}
    rows=[]
    def inspect(name,data,steps):
        p,d,m=data
        s=report(y,p,gt,d,m)
        row=dict(model=name,side=512,updates=steps,**{k:round(float(x*100),6) for k,x in s.items() if k!='N'})
        pred=[pr[:10] for pr in d]
        for t in (.50,.75):
            a=present_targets(ref[1],gt,t)
            b=present_targets(d,gt,t)
            assert b.sum()==det_result(d,gt,t)[1].sum()
            key=str(round(t*100))
            row['hit'+key+'_all']=int(b.sum())
            row['gain'+key+'_vs_E21_J']=int((b&~a).sum())
            row['loss'+key+'_vs_E21_J']=int((a&~b).sum())
            row['hit'+key+'_top10']=int(present_targets(pred,gt,t).sum())
        rows.append(row)
        print(row,flush=True)
    inspect('E21_J_512',ref,old_steps)
    for epoch in (approved,early):
        file=folder/f'ema_{epoch:02d}.pt'
        state=torch.load(file,weights_only=True,map_location='cpu')
        if epoch==approved:
            assert sha(file)==read(folder/'regions/config.json')['init']
            for name,w in net.model.core.state_dict().items():
                assert torch.equal(w.cpu(),state[name])
        net.model.core.load_state_dict(state,strict=True)
        tag=f'VOC1214_native_ep{epoch}_512'
        _,data,sub=infer_new(net,samples,512,y)
        inspect(tag,data,epoch*new_epoch)
        meta['models'][tag]=dict(hash=sha(file),classification_global_local_both=sub)
    table(OUT/'steps_512.csv',rows)
    save(OUT/'steps_check.json',meta)


if __name__=='__main__':
    main()
