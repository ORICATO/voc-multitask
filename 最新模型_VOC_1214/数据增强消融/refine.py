"""Train a new local refinement module from scratch on the same fit subset."""
import env
import argparse,random,csv,time,copy,math
from concurrent.futures import ThreadPoolExecutor
import torch
from augment import TrainData,prepare,schedule,spec
from protocol import WORK,idsha,save,read,sha
from train import setup,savept
from infer import new_net
from regions import Regions,proposals
from anchorfree import FineHead,fine_loss
def run(a):
    setup(a.seed)
    base=WORK/a.run;info=read(base/'config.json')
    assert a.augmentation==info['args']['augmentation']
    assert {k:v for k,v in vars(a).items() if k!='run'}==spec(a.augmentation)['extra']
    assert read(base/'complete.json')['optimizer_steps']==4200
    folder=base/a.name
    folder.mkdir(exist_ok=True)
    if (folder/'config.json').exists():raise FileExistsError(folder)
    weights=base/f'ema_{a.epoch:02d}.pt'
    net=new_net(weights,'cuda',info['args']['width'])
    head=torch.nn.ModuleDict({'roi':Regions(),'fine':FineHead()}).cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(head).eval().requires_grad_(False)
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.025,fused=True)
    data=TrainData(info['args']['fold'],a.augmentation)
    assert idsha(data.ids)==info['train_hash']
    save(folder/'config.json',dict(args=vars(a),source=sha(__file__),init=sha(weights),fit=idsha(data.ids),n_train=len(data.ids),
                                    parameters=sum(p.numel() for p in head.parameters())))
    steps=math.ceil(len(data.ids)/a.batch)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool,(folder/'loss.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['epoch','edge','quality','category','mask','focal','giou','confidence','lr','seconds'])
        for epoch in range(1,a.epochs+1):
            order=list(range(len(data.ids)))
            rng=random.Random(a.seed+epoch);rng.shuffle(order)
            jobs={}
            def queue(j):
                if j<steps:
                    group=order[j*a.batch:(j+1)*a.batch]
                    side,prob=schedule(a.augmentation,True,epoch,rng)
                    jobs[j]=pool.submit(data.batch,group,side,prob,a.seed*20000+epoch*3000+j)
            for j in range(4):queue(j)
            running=torch.zeros(7,device='cuda')
            for j in range(steps):
                x,v,m,b,c,y=prepare(jobs.pop(j).result(),'cuda',a.augmentation);queue(j+4)
                k=(epoch-1)*steps+j
                lr=a.lr*min(1.,(k+5)/150)*(.05+.95*.5*(1+math.cos(math.pi*k/(steps*a.epochs))))
                for group in opt.param_groups:group['lr']=lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():
                        f=[n(t) for n,t in zip(net.norms,net.backbone(x))]
                        d=net.det(f)
                        boxes,targets=proposals(d,b,c,x.shape[-1])
                    local=head['roi'].losses(f,boxes,targets,m)
                    extra=head['fine'](f)
                parts=torch.cat([local,fine_loss(extra,b,c,v)])
                loss=parts[0]+1.4*parts[1]+parts[2]+.85*parts[3]+parts[4]+2.*parts[5]+parts[6]
                loss.backward()
                for block in head.values():torch.nn.utils.clip_grad_norm_(block.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()),list(head.parameters()),1.-.983*(1.-math.exp(-(k+1)/90.)))
                running+=parts.detach()*len(x)
                if k in (0,25):print('step',k,parts.tolist(),flush=True)
            values=(running/len(data.ids)).tolist()
            elapsed=round(time.monotonic()-start,1)
            writer.writerow([epoch,*values,lr,elapsed]);stream.flush()
            print(epoch,*(round(z,4) for z in values),elapsed,flush=True)
            if epoch%5==0 or epoch==a.epochs:savept(folder/f'ema_{epoch:02d}.pt',ema.state_dict())
    save(folder/'complete.json',dict(epochs=epoch,steps=steps*epoch,seconds=elapsed,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('--epoch',type=int,required=True)
    p.add_argument('--name',default='regions');p.add_argument('--seed',type=int,default=879)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--side',type=int,default=576)
    p.add_argument('--lr',type=float,default=.0008);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--augmentation',required=True,choices=env.MODES.values())
    run(p.parse_args())
