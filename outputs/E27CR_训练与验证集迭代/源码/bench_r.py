"""Interleaved single-image timing on fixed validation images. No annotations."""
import argparse,time,platform,itertools
from pathlib import Path
import numpy as np
import torch
from inference import preprocess
from rmodel import load_r,DEFAULT
from rstudy import ROOT,protocol,image_path,ids,digest,write,save_csv

@torch.inference_mode()
def run(a):
    protocol()
    gpu=torch.cuda.is_available()
    def sync():
        if gpu:torch.cuda.synchronize()
    net=load_r(a.full)
    chosen=ids("validation")
    rng=np.random.default_rng(42)
    selected=rng.permutation(chosen).tolist()[:a.count+6]
    records=[]
    calls=[]
    orders=list(itertools.permutations(["S+","R_full","R"]))
    hook=net.plus.original.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
    try:
        for i,k in enumerate(selected):
            one=[preprocess(image_path(k),512)]
            times={}
            outputs={}
            for name in orders[i%len(orders)]:
                sync()
                if gpu:torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                if name=="S+":result=net.plus(one,name)
                elif name=="R_full":result=net.compare(one,["R"],compact=False)["R"]
                else:result=net(one,"R")
                sync()
                elapsed=(time.perf_counter()-start)*1000
                times[name]=elapsed
                times[name+"_peak_MB"]=torch.cuda.max_memory_allocated()/1e6 if gpu else 0
                assert len(result)==1
                outputs[name]=result[0]
            for k in ("scores","boxes","labels","mask","class_present","class_probabilities"):
                np.testing.assert_array_equal(outputs["R_full"][k],outputs["R"][k])
            if i>=6:records.append(dict(image_id=k,**times))
            if i%16==5:print("warm + timed",i+1,flush=True)
    finally:hook.remove()
    assert len(records)==a.count and calls==[1]*(3*len(selected))
    summary=dict(cuda=gpu,device=torch.cuda.get_device_name() if gpu else platform.processor(),torch=str(torch.__version__),
        python=platform.python_version(),numpy=np.__version__,cuda_version=torch.version.cuda,threads=torch.get_num_threads(),
        n=len(records),seed=42,excluded_warmup=6,precision="FP32",batch=1,checkpoint=digest(a.full),
        scope="Single-image model call including CPU and GPU postprocessing, excluding model load, JPEG decode, preprocessing and file writes. Six permutations of S+, R_full (training-only outputs kept), R (inference) cycled across images. All timing conditions include identical loaded parameters.")
    for name in ["S+","R_full","R"]:
        x=np.array([r[name] for r in records])
        summary[name]=dict(median_ms=float(np.median(x)),mean_ms=float(x.mean()),p90_ms=float(np.percentile(x,90)),peak_MB=max(r[name+"_peak_MB"] for r in records))
    summary["median_paired_gap_ms"]=float(np.median([r["R"]-r["S+"] for r in records]))
    summary["median_paired_saving_ms"]=float(np.median([r["R_full"]-r["R"] for r in records]))
    a.output.mkdir(exist_ok=True,parents=True)
    save_csv(a.output/"latency.csv",records)
    write(a.output/"latency.json",summary)
    print(summary)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--output",type=Path,default=ROOT/"评估")
    a=p.parse_args()
    if not 1<=a.count<=309:p.error("count must be in [1,309]")
    run(a)

