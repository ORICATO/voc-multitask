"""Run in order. Stages are atomic at complete.json. Keep logs on failure."""
import env
import sys, subprocess, argparse, datetime
from protocol import save,read
work=env.WORK
def launch(tag,script,*args):
    cmd=[sys.executable,'-B','-u',str(env.BASE/(script+'.py')),*args]
    meta=dict(stage=tag,argv=cmd,start=datetime.datetime.now().isoformat())
    print(tag,meta['start'],flush=True)
    save(work/'status.json',dict(meta,state='running'))
    with (work/(tag+'.log')).open('ab') as log:
        proc=subprocess.run(cmd,cwd=env.BASE,stdout=log,stderr=subprocess.STDOUT)
    save(work/'status.json',dict(meta,state='failed' if proc.returncode else 'done',exit_code=proc.returncode))
    proc.check_returncode()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checked',action='store_true',help='Use preceding check.py results in this work directory')
    parser.add_argument('--train-only',action='store_true')
    args=parser.parse_args()
    work.mkdir(parents=True,exist_ok=True)
    if not args.checked:launch('check','check')
    assert read(work/'checks.json')['rng']
    for group in 'AB':
        folder=work/group
        mode=['--augmentation',env.MODES[group]]
        if not (folder/'complete.json').exists():
            resume=['--resume'] if (folder/'resume.pt').exists() else []
            launch(group+'_joint','joint',group,'--fold','-1','--batch','4','--accum','3','--kd','1',*mode,*resume)
        if not (folder/'regions/complete.json').exists():
            launch(group+'_refine','refine',group,'--epoch','30','--batch','6',*mode)
    if not args.train_only:
        for group in 'AB':
            if not (work/group/'validation/verified.json').exists():
                launch(group+'_validation','score',group)
        launch('report','report')
    save(work/'status.json',dict(state='complete',train_only=args.train_only))
if __name__=='__main__':main()
