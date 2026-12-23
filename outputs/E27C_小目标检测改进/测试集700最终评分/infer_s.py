"""Final image-only inference with frozen E27C-S. No target annotation input."""
import sys,time,argparse,zipfile
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"源码"),str(ROOT.parent/"combo3_ep27_C512_700最终评分")]
from settings import digest,read,write,plan
from detect import DEFAULT,load_detector,params
from inference import preprocess
from deliver import export_predictions,save_package

@torch.inference_mode()
def run(data,dest):
    ckpt=digest(DEFAULT)
    assert ckpt=="177f6dd847bc13526198e11755cada6fcaa6697c3208e4294cdb1d7c920ab914"
    assert ckpt==read(ROOT/"复核"/"完整权重核验.json")["checkpoint_sha256"]
    assert digest(ROOT/"模型参数"/"locked.json")=="a2b51378f79cfc936a4746452f0f8d66b4bff6e52965754ad4dd9ef799e454e3"
    split=data/"split_test.txt"
    assert digest(split)=="47ff7ab509e68898e04135dda7c501a9ce56c36464b22dfa13cae99de91ef5e3"
    names=split.read_text(encoding="utf-8-sig").split()
    assert len(names)==len(set(names))==700 and not set(names).intersection((data/"split_trainval.txt").read_text(encoding="utf-8-sig").split())
    folder=data/"test"/"test_images"
    assert all((folder/f"{i}.jpg").is_file() for i in names)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=load_detector(DEFAULT,device)
    assert not net.training and net.config==params()["plans"]["S"] and net.base==plan()
    dest.mkdir(exist_ok=False)
    print("S locked",ckpt,device,"700 unique IDs",flush=True)
    t=time.monotonic();observed=[];results=[]
    hook=net.student.backbone.register_forward_hook(lambda m,x,y:observed.append(len(x[0])))
    try:
        for i in range(0,len(names),4):
            chunk=names[i:i+4]
            batch=[preprocess(folder/f"{n}.jpg",512) for n in chunk]
            out=net(batch)
            assert len(out)==len(chunk)
            for d in out:
                assert len(d["boxes"])==len(d["labels"])==len(d["scores"])<=100
                assert np.isfinite(d["scores"]).all() and np.isfinite(d["boxes"]).all()
                assert np.all((d["scores"]>=0)&(d["scores"]<=1))
                assert np.all(d["boxes"][:,2:]>d["boxes"][:,:2])
                assert d["mask"].max()<=20
            results.extend(out)
            if len(results)%100==0:print("E27C-S",len(results),"/700",round(time.monotonic()-t,1),"s",flush=True)
    finally:hook.remove()
    assert observed==[4]*175 and len(results)==700
    elapsed=time.monotonic()-t
    scores=np.stack([r["class_probabilities"] for r in results])
    np.testing.assert_array_equal(scores>=net.base["classification"]["thresholds"],np.stack([r["class_present"] for r in results]))
    arrays={k:np.concatenate([r[k] for r in results]) for k in ("boxes","labels","scores")}
    np.savez_compressed(dest/"raw.npz",ids=names,probs=scores,counts=[len(r["scores"]) for r in results],**arrays)
    omitted=export_predictions(dest/"predictions",results,names)
    save_package(dest/"predictions")
    assert digest(DEFAULT)==ckpt
    info=dict(recipe="E27C-S",mode="joint",canvas=512,precision="FP32",device=device,n_images=len(names),
              backbone_images=sum(observed),batches=len(observed),elapsed_with_io=elapsed,
              checkpoint_sha256=ckpt,config_sha256=digest(ROOT/"模型参数"/"locked.json"),ids_sha256=digest(split),
              raw_sha256=digest(dest/"raw.npz"),package_sha256=digest(dest/"predictions.zip"),omitted_boxes=omitted)
    write(dest/"manifest.json",info)
    print(info,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--dest",type=Path,default=HERE/"S")
    a=p.parse_args()
    run(a.data,a.dest)
