"""Run a finite sequence of local training or evaluation commands, with a separate log per child."""
import subprocess,time,sys,json,os
from pathlib import Path
from protocol import WORK,read,save
def main(plan):
    allowed={'train.py','screen.py','fit_regions.py','extract.py','calibrate.py','pack.py','evaluate.py','stress.py','ranker.py','support_test.py','weight_average.py'}
    config=read(plan);jobs=config['commands']
    status=plan.with_suffix('.status.json')
    if status.exists():raise FileExistsError(status)
    def log(**fields):
        save(status,dict(wall=time.strftime('%Y-%m-%d %H:%M:%S'),**fields))
    for j,item in enumerate(jobs):
        name=item['log']
        if 'await' in item:
            log(task=name,state='waiting',index=j)
            start=time.monotonic()
            while not (WORK/item['await']).is_file():
                if time.monotonic()-start>7200:raise TimeoutError(item['await'])
                time.sleep(10)
        args=item['args'].split()
        if args[0] not in allowed or not name.replace('_','').isalnum():raise ValueError(item)
        log(task=name,state='running',index=j)
        with (WORK/(name+'.log')).open('xb') as out,(WORK/(name+'.err')).open('xb') as err:
            cmd=[sys.executable,'-u','-B',str(Path(__file__).with_name(args[0])),*args[1:]]
            t=time.monotonic()
            p=subprocess.Popen(cmd,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            print(name,p.pid,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
            log(task=name,state='running',index=j,pid=p.pid)
            code=p.wait()
            print(name,'exit',code,'seconds',round(time.monotonic()-t,1),flush=True)
            if code:
                log(task=name,index=j,state='failed',code=code)
                raise SystemExit(code)
    log(state='complete',count=len(jobs))
if __name__=='__main__':main(Path(sys.argv[1]))
