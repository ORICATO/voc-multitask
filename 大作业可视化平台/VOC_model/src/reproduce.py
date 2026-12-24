"""Reproduce the selected recipe in a new working directory. No downloads or automatic submissions."""
import argparse,os,subprocess,sys
from pathlib import Path
from protocol import ROOT,WORK,DATA,read,sha,split,outer
from backbone import FILE,SHA
from distill import RT_FILE,RT_SHA
from pack import source

def execute(*args):
    print('>',*args,flush=True)
    subprocess.run([sys.executable,'-u','-B',str(Path(__file__).with_name(args[0]+'.py')),*map(str,args[1:])],check=True)
def fit(name,fold):
    execute('train',name,'--fold',fold,'--batch',4,'--accum',3,'--kd',1.0)
    execute('fit_regions',name,'--epoch',30,'--batch',6)
def main(a):
    policy=ROOT/'recipe';spec=read(policy/'locked.json')
    assert spec['policy']==sha(policy/'policy.json') and spec['code']==source()
    assert sha(WORK/FILE)==SHA
    assert sha(os.environ.get('RT_WEIGHTS',WORK/RT_FILE))==RT_SHA
    outer()
    if a.mode=='check':
        execute('selftest')
        print('Ready. Training will use',DATA,'and write to',WORK)
        return
    if a.mode=='calibrate':
        caches=[]
        for fold in range(3):
            run='D'+str(fold)
            fit(run,fold)
            execute('extract',run,'--epochs',30,'--sides',576,'--batch',3)
            caches.append(run+'/regions/cache_30_576')
        # The result remains separate from the archived policy.
        execute('calibrate','recalibration',*caches,'--rank','--extend')
        return
    fold=3 if a.mode=='review' else -1
    run='D3' if fold==3 else 'Full'
    model=WORK/run/'retrained.pth'
    fit(run,fold)
    execute('pack','assemble',run,policy,'--path',model)
    print('Model',model)
    if a.evaluate:
        execute('evaluate','review' if fold==3 else 'validation',WORK/run/'assessment','--path',model)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','calibrate','review','train'])
    p.add_argument('--evaluate',action='store_true')
    main(p.parse_args())
