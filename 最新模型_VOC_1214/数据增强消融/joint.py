"""Fit from the original Meta weights. This program never scores the outer validation set."""
import env
import math,csv,copy,time,random,sys,argparse,os,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch,torchvision,timm
from augment import TrainData,prepare,schedule,spec
from protocol import ROOT,WORK,split,sha,idsha,save,read
from network import Joint,task_loss
from backbone import SHA,URL

def statehash(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def savept(path,data):
    temp=path.with_suffix('.partial')
    torch.save(data,temp)
    temp.replace(path)
def setup(seed):
    if not torch.cuda.is_available():raise RuntimeError('This training run requires a local CUDA GPU')
    torch.set_num_threads(3)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
def optimizer(model,a):
    groups={}
    for n,p in model.named_parameters():
        mult=1.
        if n.startswith('backbone.'):
            k=int(n.split('.')[2]) if n.startswith('backbone.stages.') else -1
            mult=a.backbone_lr/a.lr*[.32,.42,.6,.83,1.][k+1]
        elif n.startswith('cls.fc'):mult=1.6
        decay=a.wd if p.ndim>1 and not n.endswith('bias') else 0.
        groups.setdefault((mult,decay),[]).append(p)
    return torch.optim.AdamW([dict(params=g,lr=a.lr*m,mult=m,weight_decay=d) for (m,d),g in groups.items()],fused=True)
def run(a):
    if a.augmentation!='full':
        a.sizes=[576];a.mosaic=0.
    assert not a.paste and a.fold==-1 and a.smoke==0
    assert {k:v for k,v in vars(a).items() if k not in ('run','fold','resume','paste')}==spec(a.augmentation)['core']
    setup(a.seed)
    folder=WORK/a.run;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'config.json').exists() and not a.resume:raise FileExistsError(folder)
    if (folder/'complete.json').exists():raise FileExistsError('completed run')
    train,dev=split(a.fold)
    dataset=TrainData
    if a.paste:
        from paste import PasteData
        dataset=PasteData
    init=time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(dataset,a.fold,a.augmentation)
        model=Joint(True,a.drop_path,a.width)
        digest=statehash(model)
        body=statehash(model.backbone)
        model=model.cuda().to(memory_format=torch.channels_last)
        ema=copy.deepcopy(model).eval().requires_grad_(False)
        opt=optimizer(model,a);data=future.result()
    assert data.ids==train and not set(train).intersection(dev)
    model.train()
    if a.kd:
        from distill import RTFeatures,Match
        with torch.random.fork_rng(devices=[0]):
            teacher=RTFeatures().cuda().to(memory_format=torch.channels_last)
            adapter=Match(model.det,a.width).cuda().to(memory_format=torch.channels_last)
        opt.add_param_group(dict(params=list(adapter.parameters()),lr=a.lr,mult=1.,weight_decay=.025))
    # On a shared desktop retain the same batch, weights and optimizer settings.
    # Recompute block activations during backward when available GPU memory is low.
    free_bytes=torch.cuda.mem_get_info()[0]
    # Under WDDM the runtime may count other processes' memory as available.
    try:
        import subprocess
        physical=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],
                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=10).strip())
        free_bytes=min(free_bytes,physical*2**20)
    except (ValueError,OSError,subprocess.SubprocessError):
        pass
    use_checkpoint=free_bytes < 9.5*2**30
    if a.resume and (folder/'memory.json').exists():
        use_checkpoint=read(folder/'memory.json')['checkpoint']
    if use_checkpoint:
        for stage in model.backbone.stages:stage.grad_checkpointing=True
    if not a.resume:save(folder/'memory.json',dict(free_GiB=free_bytes/2**30,checkpoint=use_checkpoint))
    print('GPU free after setup',round(free_bytes/2**30,2),'GiB. Recompute during backward',use_checkpoint,flush=True)
    steps=math.ceil(len(train)/a.batch)
    if a.smoke:steps=a.smoke
    config=dict(args={k:v for k,v in vars(a).items() if k!='resume' and (k not in ('paste','kd') or v)},n_train=len(train),n_held=len(dev),train_hash=idsha(train),held_hash=idsha(dev),
                init=SHA,source=URL,init_state=digest,backbone_state=body,device=torch.cuda.get_device_name(),steps_per_epoch=steps,
                parameters=sum(p.numel() for p in model.parameters()),software=[sys.version,torch.__version__,torchvision.__version__,timm.__version__],
                source_hash={s:sha(ROOT/'src'/(s+'.py')) for s in ['protocol','data','backbone','dense','network','train']})
    if a.paste:config['source_hash']['paste']=sha(Path(__file__).with_name('paste.py'))
    if a.kd:
        config['teacher']=teacher.source
        config['source_hash']['distill']=sha(ROOT/'src/distill.py')
    reference=read(env.ARCH/'config.json')
    for key in ('train_hash','init_state','backbone_state','teacher','steps_per_epoch','source_hash','software'):
        assert config[key]==reference[key],key
    config['training_files']={s:sha(env.BASE/s) for s in ('joint.py','augment.py','env.py')}
    start=1;elapsed=0.
    if a.resume:
        assert config==read(folder/'config.json')
        prev=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        for obj,key in [(model,'model'),(ema,'ema'),(opt,'opt')]:obj.load_state_dict(prev[key])
        if a.kd:adapter.load_state_dict(prev['adapter'])
        start=prev['epoch']+1;elapsed=prev['elapsed']
        torch.cuda.set_rng_state(prev['cuda_rng']);torch.set_rng_state(prev['cpu_rng'])
        del prev
        log=(folder/'loss.csv').read_text('utf8').splitlines()[:start]
        (folder/'loss.csv').write_text('\n'.join(log)+'\n','utf8')
    else:save(folder/'config.json',config)
    print(a.run,config['device'],len(train),'fit',len(dev),'held out',steps,'steps/epoch',config['parameters'],'params',round(time.monotonic()-init,2),'s init',flush=True)
    starttime=time.monotonic()-elapsed
    src=list(model.parameters());dst=list(ema.parameters())
    trainable=src+list(adapter.parameters()) if a.kd else src
    cols='total bce varifocal giou dfl ce dice aux'.split()
    if a.kd:cols.append('kd')
    with ThreadPoolExecutor(max_workers=3) as pool, (folder/'loss.csv').open('a',encoding='utf8',newline='') as stream:
        writer=csv.writer(stream)
        if start==1:writer.writerow(['epoch','step',*cols,'head_lr','grad_norm','seconds','peak_GiB'])
        for ep in range(start,a.epochs+1):
            order=list(range(len(train)));rng=random.Random(a.seed*1000+ep);rng.shuffle(order)
            final=ep>a.epochs-a.clean
            jobs={}
            def queue(j):
                if j>=steps:return
                idx=order[j*a.batch:(j+1)*a.batch]
                side,prob=schedule(a.augmentation,False,ep,rng)
                jobs[j]=pool.submit(data.batch,idx,side,prob,a.seed*100000+ep*10000+j,.48 if final else 1.)
            for j in range(4):queue(j)
            running=torch.zeros(len(cols)+1,device='cuda');count=0
            opt.zero_grad(set_to_none=True)
            for j in range(steps):
                batch=prepare(jobs.pop(j).result(),'cuda',a.augmentation);queue(j+4)
                k=(ep-1)*steps+j
                end=steps*a.epochs
                warm=steps*min(3.,.12*a.epochs)
                lr=a.lr*min(1.,(k+5)/max(warm,1.))*(.04+.96*.5*(1+math.cos(math.pi*max(k-warm,0.)/max(end-warm,1.))))
                for group in opt.param_groups:group['lr']=lr*group['mult']
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if a.kd:guides=teacher(batch[0])
                    out=model(*batch[:2])
                loss,parts=task_loss(out,batch,min(k/max(1.,steps*4.),1.),a.weights)
                if a.kd:
                    kd=adapter(guides,batch[1])
                    gain=a.kd*min((k+1)/(steps*3.),1.)
                    loss=loss+gain*kd
                    parts=torch.cat([loss.detach()[None],parts[1:],kd.detach()[None]])
                    del guides,kd
                n=len(batch[0]);count+=n
                (loss*n).backward()
                del out,loss,batch
                if (j+1)%a.accum==0 or j+1==steps:
                    torch._foreach_mul_([p.grad for p in trainable if p.grad is not None],1./count)
                    norm=torch.nn.utils.clip_grad_norm_(trainable,5.,error_if_nonfinite=True)
                    opt.step();opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        torch._foreach_lerp_(dst,src,1.-a.ema*(1.-math.exp(-(k+1)/(a.accum*130.))))
                    count=0
                else:norm=running.new_zeros(())
                running+=torch.cat([parts,norm.reshape(1)])*n
                if (ep==1 and j in [0,5,30,90]) or a.smoke:
                    print('step',j,'losses',[round(z,4) for z in parts.tolist()],'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'s',round(time.monotonic()-starttime,1),flush=True)
            stats=(running/(steps*a.batch if a.smoke else len(train))).tolist()
            elapsed=round(time.monotonic()-starttime,2);peak=round(torch.cuda.max_memory_allocated()/2**30,3)
            writer.writerow([ep,k+1,*stats[:-1],lr,stats[-1]*a.accum,elapsed,peak]);stream.flush()
            print(ep,*(round(z,4) for z in stats[:-1]),'s',elapsed,'peak GiB',peak,flush=True)
            if not a.smoke and (ep%a.save_every==0 or ep==a.epochs or ep in a.extra):
                savept(folder/f'ema_{ep:02d}.pt',ema.state_dict())
                if ep!=a.epochs:
                    savept(folder/'resume.pt',dict(epoch=ep,model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),elapsed=elapsed,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),adapter=adapter.state_dict() if a.kd else None))
    save(folder/'complete.json',dict(epochs=ep,optimizer_steps=ep*math.ceil(steps/a.accum),batches=ep*steps,seconds=time.monotonic()-starttime,peak_GiB=peak,smoke=a.smoke))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('--fold',type=int,required=True,choices=[-1,0,1,2,3])
    p.add_argument('--seed',type=int,default=142);p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--lr',type=float,default=.00065);p.add_argument('--backbone-lr',type=float,default=.000035)
    p.add_argument('--wd',type=float,default=.04);p.add_argument('--drop-path',type=float,default=.1)
    p.add_argument('--width',type=int,default=128);p.add_argument('--ema',type=float,default=.992)
    p.add_argument('--weights',type=float,nargs=3,default=[4.,.45,1.8])
    p.add_argument('--batch',type=int,default=6);p.add_argument('--accum',type=int,default=2)
    p.add_argument('--side',type=int,default=576);p.add_argument('--sizes',type=int,nargs='+',default=[448,512,512,576])
    p.add_argument('--mosaic',type=float,default=.22);p.add_argument('--clean',type=int,default=6)
    p.add_argument('--save-every',type=int,default=5);p.add_argument('--extra',type=int,nargs='*',default=[])
    p.add_argument('--smoke',type=int,default=0);p.add_argument('--resume',action='store_true')
    p.add_argument('--paste',action='store_true')
    p.add_argument('--kd',type=float,default=0.)
    p.add_argument('--augmentation',required=True,choices=env.MODES.values())
    run(p.parse_args())
