"""Strictly combine trained branches and a fixed postprocessing policy. Lock before scoring."""
import argparse,sys
from pathlib import Path
import torch
from protocol import ROOT,WORK,NAMES,sha,idsha,save,read,split
from backbone import SHA,URL
from unified import construct
from predict import FORMAT
from train import savept
INFERENCE=['predict','unified','infer','backbone','network','dense','regions','anchorfree','data','protocol','policy','segment','exports','metrics','evaluate','uncertainty']
INFERENCE.extend(['support','ranker'])
def source():
    return {f:sha(Path(__file__).with_name(f+'.py')) for f in INFERENCE}
def assemble(run,recipe,path):
    conf=read(WORK/run/'config.json')
    spec=read(recipe/'locked.json')
    rule=read(recipe/'policy.json')
    assert spec['policy']==sha(recipe/'policy.json') and spec['code']==source()
    assert conf['args']['fold'] in (-1,3)
    assert conf['init']==SHA and conf['source']==URL
    assert [(i['epoch'],i['weight']) for i in conf.get('soup',[])]==[tuple(p) for p in spec['soup']]
    fit,dev=split(conf['args']['fold'])
    assert conf['train_hash']==idsha(fit) and conf['held_hash']==idsha(dev)
    assert not set(fit)&set(dev)
    assert {k:v for k,v in conf['args'].items() if k not in ('run','fold')}==spec['core']
    extra=WORK/run/spec['extra']['name']
    reg=read(extra/'config.json')
    assert reg['fit']==conf['train_hash'] and {k:v for k,v in reg['args'].items() if k!='run'}==spec['extra']
    assert read(WORK/run/'complete.json')['epochs']==conf['args']['epochs']
    assert read(extra/'complete.json')['epochs']==reg['args']['epochs']
    assert spec['extra']['epoch']==spec['epoch']
    model=construct(WORK/run,spec['epoch'],spec['region_epoch'],conf['args']['width'],'cpu',spec['extra']['name'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    savept(path,dict(format=FORMAT,classes=NAMES,width=conf['args']['width'],policy=rule,model=model.state_dict()))
    lock=dict(run=run,fold=conf['args']['fold'],train=conf['train_hash'],n_train=len(fit),file=path.name,bytes=path.stat().st_size,
              sha256=sha(path),parameters=sum(p.numel() for p in model.parameters()),buffers_and_parameters=len(model.state_dict()),
              original_pretraining=SHA,core_checkpoint=reg['init'],region_checkpoint=sha(extra/f"ema_{spec['region_epoch']:02d}.pt"),
              prescription=sha(recipe/'locked.json'),code=source(),policy=spec['policy'])
    save(path.with_suffix('.json'),lock)
    print(path,lock['sha256'],lock['parameters'],flush=True)
def freeze(base,recipe,name,e):
    conf=read(WORK/base/'config.json')
    ext=read(WORK/base/name/'config.json')
    assert conf['args']['fold'] in (0,1,2)
    assert ext['fit']==conf['train_hash']
    if (recipe/'locked.json').exists():raise FileExistsError(recipe/'locked.json')
    save(recipe/'locked.json',dict(core={k:v for k,v in conf['args'].items() if k not in ('run','fold')},
          extra={k:v for k,v in ext['args'].items() if k!='run'},epoch=ext['args']['epoch'],region_epoch=e,
          soup=[(i['epoch'],i['weight']) for i in conf.get('soup',[])],policy=sha(recipe/'policy.json'),code=source()))
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','assemble']);p.add_argument('run');p.add_argument('recipe',type=Path)
    p.add_argument('--path',type=Path);p.add_argument('--name',default='regions');p.add_argument('--re',type=int,default=30)
    a=p.parse_args()
    if a.action=='freeze':freeze(a.run,a.recipe,a.name,a.re)
    else:assemble(a.run,a.recipe,a.path)
