"""Deployment and timing checks after locking. Uses only split IDs and training images."""
import itertools,time
from pathlib import Path
import numpy as np
from settings import ROOT,ids,image_path,digest,write,read,WEIGHT
from rstudy import protocol
from deploy import DEFAULT,DELTA,unpack,Experiment,load_abc,state_hash,OPTIONS,setup
from abc_model import student,transfer,retrained,base_compare,original_policy,preprocess
from score_abc import fingerprint,validate,save_csv
from final_lock import verify,LOCK
import torch

def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()

@torch.inference_mode()
def run():
    verify();protocol();setup()
    d='cuda' if torch.cuda.is_available() else 'cpu'
    full=unpack(DEFAULT)
    delta=unpack(DELTA)
    original=student("cpu")
    assert state_hash(full["student"])==state_hash(original.state_dict())==state_hash(delta["student"])
    assert full['plans']==delta['plans']
    for group in ('B','C','F'):
        assert state_hash(full["extensions"][group])==state_hash(delta["extensions"][group])
    names=np.random.default_rng(42).permutation(ids("train")).tolist()[:54]
    batch=[preprocess(image_path(j),512) for j in names[:4]]
    codes=("J","A","B","C")
    models={k:Experiment(full,k,d).eval().requires_grad_(False) for k in codes}
    refs={}
    for code in codes:
        refs[code]=[fingerprint(p) for p in models[code](batch)]
    raw=original.to(d)
    frozen=transfer(d)
    check=retrained(d)
    assert state_hash(frozen.state_dict())==state_hash(models["B"].model.state_dict())
    assert state_hash(check.state_dict())==state_hash(models["C"].model.state_dict())
    ctrl=base_compare(raw,batch,{"A":original_policy()})
    for code in ("J","A"):assert refs[code]==[fingerprint(p) for p in ctrl[code]]
    for code in OPTIONS:
        m=Experiment(delta,code,d).eval().requires_grad_(False)
        assert not any(p.requires_grad for p in m.parameters())
        seen=[]
        hook=m.student.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
        try:items=m(batch)
        finally:hook.remove()
        assert seen==[4]
        if code in refs:assert refs[code]==[fingerprint(p) for p in items]
        for j,q in enumerate(items):validate(q,dict(shape=batch[j][1].original_size))
        print(code,"verified",flush=True)
        del m
    del delta,check,raw,original,ctrl,frozen,full
    if d=="cuda":torch.cuda.empty_cache()
    schedules=list(itertools.permutations(codes))
    rows=[]
    for i,name in enumerate(names):
        one=[preprocess(image_path(name),512)]
        times={}
        order=schedules[(i-6)%len(schedules)]
        for code in order:
            sync()
            start=time.perf_counter()
            prediction=models[code](one)
            sync()
            times[code]=(time.perf_counter()-start)*1000
            del prediction
        if i>=6:rows.append(dict(image_id=name,order=" ".join(order),**times))
        if i%12==5:print("warmup + timed",i+1,flush=True)
    stats={}
    for code in codes:
        vals=[r[code] for r in rows]
        stats[code]=dict(parameters=sum(p.numel() for p in models[code].parameters()),median_ms=float(np.median(vals)),
            mean_ms=float(np.mean(vals)),p90_ms=float(np.percentile(vals,90)))
    record=dict(groups=stats,n=len(rows),seed=42,device=torch.cuda.get_device_name() if d=="cuda" else "cpu",split="train",torch=str(torch.__version__),
        warmups=6,settings_checked=OPTIONS,digest=digest(DEFAULT),delta=digest(DELTA),lock=digest(LOCK),
        verification="E21 body and all branch tensors equivalent, 4 images per mode, one backbone pass per batch.",
        timing="All 24 permutations twice. Synchronized model call with postprocessing. No I/O or image preprocessing.")
    save_csv(ROOT/"评估/推理耗时.csv",rows)
    write(ROOT/"评估/交付核验.json",record)
    print(record)
if __name__=="__main__":run()
