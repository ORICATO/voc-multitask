"""One locked R pass, exporting both raw floats and actual course XMLs before scoring."""
from pathlib import Path
import sys,time,argparse
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"源码"))
from settings import read,write,digest
from rmodel import DEFAULT,load_r,lock
from export_images import export

@torch.inference_mode()
def run(data,dest):
    record=read(ROOT/"评估"/"final.json")
    assert digest(DEFAULT)==record["checkpoint"]=="e69f2c2aa5f4d18045429c669fc6bcf1eddefc3512d975e2c2c3b4ca7eb07255"
    assert digest(ROOT/"增量"/"selection.json")==record["selection"]=="1cd08ad507536240cffa715a57f4de35298ec456bbf30a8cf8855054594769a4"
    idsfile=data/"split_test.txt"
    assert digest(idsfile)=="47ff7ab509e68898e04135dda7c501a9ce56c36464b22dfa13cae99de91ef5e3"
    names=idsfile.read_text(encoding="utf-8-sig").split()
    assert len(set(names))==len(names)==700
    assert not set(names).intersection((data/"split_trainval.txt").read_text(encoding="utf-8-sig").split())
    folder=data/"test"/"test_images"
    assert all((folder/f"{sid}.jpg").is_file() for sid in names)
    net=load_r()
    assert net.spec==lock() and net.spec["primary"]=="R" and not net.training
    results=[];sizes=[]
    def capture(m,inputs,out):
        assert inputs[1]=="R"
        sizes.append(len(out))
        for r in out:
            assert len(r["scores"])==len(r["labels"])==len(r["boxes"])<=100
            assert np.isfinite(r["boxes"]).all() and (r["boxes"][:,2:]>r["boxes"][:,:2]).all()
            assert np.all((r["scores"]>=0)&(r["scores"]<=1))
            assert np.all((r["labels"]>=1)&(r["labels"]<=20)) and r["mask"].max()<=20
            np.testing.assert_array_equal(r["class_present"],r["class_probabilities"]>=net.plus.original.base["classification"]["thresholds"])
            results.append({k:r[k] for k in ("scores","labels","boxes","class_probabilities")})
    hook=net.register_forward_hook(capture)
    t=time.monotonic()
    print("R verified, 700 held images",flush=True)
    try:info=export(net,names,folder,dest,"R")
    finally:hook.remove()
    assert len(results)==info["backbone_images"]==700 and sizes==[4]*175
    arrays={k:np.concatenate([r[k] for r in results]) for k in ("boxes","labels","scores")}
    np.savez_compressed(dest/"raw.npz",ids=names,probs=np.stack([r["class_probabilities"] for r in results]),
                        counts=[len(r["scores"]) for r in results],**arrays)
    assert digest(DEFAULT)==record["checkpoint"]
    info.update(checkpoint_sha256=record["checkpoint"],config_sha256=record["selection"],ids_sha256=digest(idsfile),
        raw_sha256=digest(dest/"raw.npz"),device=str(next(net.parameters()).device),precision="FP32",
        mode="joint",canvas=512,elapsed_with_export=time.monotonic()-t)
    write(dest/"manifest.json",info)
    print(info,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--dest",type=Path,default=HERE/"R")
    a=p.parse_args()
    run(a.data,a.dest)
