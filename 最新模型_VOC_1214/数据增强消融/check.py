import env, shutil, random
import torch,numpy as np
from protocol import sha,read,save,outer,idsha,load,targets
from backbone import FILE,SHA
from distill import RT_FILE,RT_SHA
from augment import TrainData,schedule,prepare
import data
from pack import source

def check():
    torch.set_num_threads(3)
    a,v=outer()
    work=env.WORK
    work.mkdir(parents=True,exist_ok=True)
    ref=env.REF
    conf=read(env.ARCH/'config.json')
    lock=read(ref/'recipe/locked.json')
    model=read(ref/'model/VOC_ConvNeXtV2_Base.json')
    val=read(ref/'validation/verified.json')
    native=read(env.HOME/'验证集逐图对比/基础三头核验.json')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert conf['train_hash']==model['train']==idsha(a) and val['ids']==idsha(v)
    assert model['sha256']==val['weight']==native['weight']
    assert lock['code']==source()==model['code']
    assert lock['core']=={k:u for k,u in conf['args'].items() if k not in ('run','fold')}
    assert lock['extra']=={k:u for k,u in read(env.ARCH/'regions/config.json')['args'].items() if k!='run'}
    files=[(env.PRE/FILE,SHA),(env.PRE/RT_FILE,RT_SHA),(ref/'recipe/policy.json',lock['policy']),
        (ref/'recipe/locked.json',model['prescription']),(ref/'model'/model['file'],model['sha256']),
        (env.DATASET/'阶段权重/Full/ema_30.pt',model['core_checkpoint']),
        (env.DATASET/'阶段权重/Full/regions/ema_30.pt',model['region_checkpoint']),
        (ref/'validation/predictions.zip',val['export_sha256']),
        (env.HOME/'验证集逐图对比/基础三头_验证315.zip',native['archive'])]
    for p,h in files:assert sha(p)==h,p
    if not (work/FILE).exists():shutil.copyfile(env.PRE/FILE,work/FILE)
    assert sha(work/FILE)==SHA
    ds=TrainData(-1,'none')
    t=ds.batch([0,5,20,71],576,0,42)
    assert all(torch.equal(x,y) for x,y in zip(t,ds.batch([0,5,20,71],576,0,1)))
    torch.manual_seed(9)
    x,vv,m,bb,cc,yy=prepare(t,'cpu','none')
    state=torch.get_rng_state()
    torch.manual_seed(9)
    aug=data.prepare(t,'cpu')
    assert torch.equal(state,torch.get_rng_state()) and not torch.equal(x,aug[0])
    assert torch.equal(x,data.normalize(t[0])*vv[:,None])
    ds.mode='basic'
    b=ds.batch([0,5,20,71],576,0,42)
    assert not torch.equal(t[0],b[0])
    ds.mode='full'
    for mode in env.MODES.values():
        for reg in (True,False):
            rng=random.Random(23)
            orig=random.Random(23)
            for e in range(1,31 if reg else 41):
                pair=schedule(mode,reg,e,rng)
                expected=(orig.choice([448,512,512,576]) if e<=(27 if reg else 34) else 576,
                         (.38 if e<=26 else .06) if reg else (.22 if e<=34 else 0.))
                assert pair==(expected if mode=='full' else (576,0.))
    original=data.TrainData.__new__(data.TrainData)
    original.__dict__.update(vars(ds))
    for prob in (0.,.22,1.):
        out=ds.batch([0,5,20,71],512,prob,48)
        assert torch.all(out[2][out[1]==0]==255)
        assert torch.all((out[3]>=0)&(out[3]<=512))
        assert all(torch.equal(u,w) for u,w in zip(out,original.batch([0,5,20,71],512,prob,48)))
        torch.manual_seed(23)
        expected=data.prepare(out,'cpu')
        torch.manual_seed(23)
        assert all(torch.equal(u,w) for u,w in zip(expected,prepare(out,'cpu','full')))
    # A synthetic rectangle must still agree with its mask after each transform.
    rgb=np.zeros((80,120,3),np.uint8)
    rgb[12:65,22:97,0]=255
    mask=(rgb[:,:,0]>0).astype(np.uint8)
    ds.data=[(rgb,mask,np.array([[22,12,97,65]],np.float32),np.array([0]))]
    ds.rare=[0]
    ds.y=np.full((1,20),-1,np.int8);ds.y[0,0]=1
    for mode in ('none','basic','full'):
        ds.mode=mode
        for seed in range(10):
            im,valid,m,boxes,cats,labels=ds.one(0,576,float(mode=='full'),random.Random(seed))
            assert (m[valid==0]==255).all() and (cats==0).all() and labels[0]==1
            expected=np.zeros_like(valid)
            for x1,y1,x2,y2 in boxes.round().astype(int):
                expected[y1:y2,x1:x2]=1
            assert np.mean((m==1)!=(expected==1))<.007
            assert np.mean((m==1)!=(im[:,:,0]>128))<.007
    save(work/'checks.json',dict(train=idsha(a),validation=idsha(v),device=torch.cuda.get_device_name(),
        hashes={str(p.relative_to(env.HOME)):h for p,h in files},schedule=True,rng=True,deterministic_A=True))
    print('Reference weights, splits, policies, transforms, RNG and schedule passed',flush=True)
if __name__=='__main__':check()
