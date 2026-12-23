"""Parameter averaging. Only development-fold variants can launch screening."""
import argparse,time,shutil
from pathlib import Path
from types import SimpleNamespace
import torch
from protocol import WORK,read,sha,save
from train import savept
from screen import screen

def mix(out,items,epoch=30):
    dst=WORK/out;dst.mkdir(exist_ok=False)
    combined=None;files=[];total=0.
    for run,n,w in items:
        cfg=read(WORK/run/'config.json')
        if combined is None:
            base=cfg
            assert cfg['args']['fold'] in (-1,0,1,2,3)
        assert all(cfg[k]==base[k] for k in ('init_state','train_hash','held_hash'))
        file=WORK/run/f'ema_{n:02d}.pt'
        files.append(dict(run=run,epoch=n,weight=w,sha256=sha(file)))
        state=torch.load(file,map_location='cpu',weights_only=True)
        if combined is None:combined=state
        else:
            assert combined.keys()==state.keys()
            for k,v in combined.items():
                if v.is_floating_point():v.lerp_(state[k],w/(total+w))
                else:assert torch.equal(v,state[k])
        total+=w
    savept(dst/f'ema_{epoch:02d}.pt',combined)
    base['soup']=files
    save(dst/'config.json',base)
    if len(set(i[0] for i in items))==1:
        shutil.copyfile(WORK/items[0][0]/'loss.csv',dst/'loss.csv')
        status=read(WORK/items[0][0]/'complete.json')
        save(dst/'complete.json',dict(status,averaged_epochs=[i[1] for i in items]))
def run(name,items):
    mix(name,items)
    assert read(WORK/name/'config.json')['args']['fold'] in (0,1,2)
    screen(SimpleNamespace(run=name,epochs=[30],limit=None,sides=[576],wait=False,batch=1,fp32=True))
if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('fold',type=int);p.add_argument('--distill',action='store_true')
    p.add_argument('--output');p.add_argument('--base')
    a=p.parse_args()
    base='A'+str(a.fold)
    if a.output:
        assert read(WORK/a.base/'config.json')['args']['fold']==a.fold
        mix(a.output,[(a.base,n,1.) for n in (20,25,30,35,40)])
    elif a.distill:run('mixD'+str(a.fold),[(base,30,1.),('D'+str(a.fold),30,1.)])
    else:run('avg'+str(a.fold),[(base,n,1.) for n in (20,25,30,35,40)])
