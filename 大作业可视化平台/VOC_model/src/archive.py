"""Collect small, auditable metrics. This does not train or score anything."""
import csv,shutil,itertools
import numpy as np
from protocol import ROOT,WORK,save,read,sha,table

EXP=ROOT/'experiments'
KEYS=('F1','AP50','AP75','mIoU','mean')
RUNS=['A0','B0','A1','A2','D0','D1','D2','avg0','avg1','avg2','mixD0','D3','Full']
SELECTIONS=['Acal','Acal512','Acal640','Acal20','Asupport','Aext','Aext512','avg512','avg576','D512','D576']
def copy(f,d):
    d.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(f,d)
def settings():
    actions=[]
    for name in ['pilotB','earlyab','lateab','enhanceA','cross12r','scoreA','precisionA','distill0','temporal','temporal_eval','crossD','locked_run','curvesD']:
        actions.extend(dict(group=name,command=step['args']) for step in read(WORK/(name+'.json'))['commands'])
    actions[:0]=[dict(group='A0',command='train.py A0 --fold 0 --batch 4 --accum 3'),dict(group='A0',command='screen.py A0 --epochs 5 10 15 20 25 30 35 40 --wait')]
    j=next(j for j,r in enumerate(actions) if r['group']=='locked_run')
    actions.insert(j,dict(group='freeze',command='pack.py freeze D0 outputs/VOC_1214/recipe'))
    save(EXP/'commands.json',dict(note='Historical commands relative to the project root. Script files are in outputs/VOC_1214/src. Some independent jobs ran concurrently. See README for portable replay.',actions=actions))
def archive():
    settings()
    rows=[];stages=[]
    for run in RUNS:
        folder=WORK/run
        if not (folder/'config.json').is_file():continue
        for p in (folder,folder/'regions'):
            if not (p/'complete.json').exists():continue
            for file in ('config.json','complete.json','loss.csv','memory.json'):
                if (p/file).is_file():copy(p/file,EXP/'training'/p.relative_to(WORK)/file)
            cfg=read(p/'config.json');done=read(p/'complete.json')
            stages.append(dict(run=run,stage=p.name if p!=folder else 'joint',fit=cfg['n_train'],epochs=done['epochs'],
                              steps=done.get('steps',done.get('optimizer_steps')),seconds=done['seconds'],peak_GiB=done['peak_GiB']))
        for file in sorted(folder.glob('screen/*/summary.json')):
            data=read(file);key=file.parent.name
            for task in ('native','joint'):
                rows.append(dict(run=run,checkpoint=key,mode=task,**{k:data[task][k] for k in KEYS},sha256=data['sha256']))
    table(EXP/'stages.csv',stages)
    table(EXP/'checkpoint_scores.csv',rows)
    summary=[];byfold=[]
    for sel in SELECTIONS:
        folder=WORK/sel;metrics=[]
        for key in ('recipe.json','inputs.json','classification_search.csv','segmentation_search.csv','support_search.csv'):
            src=folder/key
            if src.is_file():copy(src,EXP/'selection'/sel/key)
        for f in range(3):
            s=read(folder/f'fold{f}/scores.json')
            metrics.append([s[k] for k in KEYS])
            byfold.append(dict(run=sel,fold=f,images=s['N'],**dict(zip(KEYS,metrics[-1]))))
        summary.append(dict(run=sel,**dict(zip(KEYS,np.mean(metrics,0))),sd=np.std(metrics,0)[-1],worst=min(v[-1] for v in metrics)))
    table(EXP/'development.csv',summary)
    table(EXP/'development_by_fold.csv',byfold)
    for r in ('Arank','Drank'):copy(WORK/r/'ranker.csv',EXP/(r+'.csv'))
    for r in ('A0','B0','A1','D0','D1','D2','A2','D3','Full'):
        for suffix in ('','roi','reg'):
            p=WORK/(r+suffix+'.log')
            if p.exists() and (WORK/r/('regions' if suffix else '')/'complete.json').is_file():copy(p,EXP/'logs'/p.name)
    versions={f:sha(ROOT/'src'/f) for f in ('train.py','network.py','dense.py','data.py','distill.py','fit_regions.py','calibrate.py','pack.py')}
    save(EXP/'source.json',versions)
    env=read(WORK/'D0/config.json')
    save(EXP/'environment.json',dict(device=env['device'],python_torch_torchvision_timm=env['software'],numpy=np.__version__,opencv='4.12.0.88',Pillow='12.3.0',lightgbm='4.7.0',scipy='1.18.1'))
    initialized=[]
    for r in ['A0','B0','A1','A2','D0','D1','D2','D3','Full']:
        path=WORK/r/'config.json'
        if path.is_file():
            conf=read(path)
            initialized.append(dict(run=r,fit=conf['n_train'],held=conf['n_held'],init=conf['init'],full_state=conf['init_state'],backbone_state=conf['backbone_state'],
                             train_hash=conf['train_hash'],held_hash=conf['held_hash'],teacher=conf.get('teacher',{}).get('sha','')))
    assert len(set(r['full_state'] for r in initialized))==len(set(r['backbone_state'] for r in initialized))==1
    table(EXP/'starts.csv',initialized)
    print('Archived',len(stages),'stages',len(rows),'checkpoint metrics',len(byfold),'policy results')
if __name__=='__main__':archive()
