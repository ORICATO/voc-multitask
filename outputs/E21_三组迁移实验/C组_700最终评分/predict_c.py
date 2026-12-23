"""One locked E21 group C pass over the specified 700 JPEGs. No label input."""
import sys,time,zipfile,os
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"源码"))
from settings import read,write,digest,NAMES,ids
from deploy import DEFAULT,load_abc,preprocess
from run_combo3 import export_image

@torch.inference_mode()
def run():
    data=Path(os.environ["VOC_DATA"])
    lock=ROOT/"方案锁定.json"
    assert digest(lock)=="f7dd06b7bcb92f163045eaad25fe6b1d0b099ca518d89b207e30561361ba1411"
    info=read(lock)
    assert info['primary']=="C"
    for name in ['C.json','E21-ABC.pth','全部部署配置.json']:
        assert digest(ROOT/name)==info['files'][name]
    for name,checksum in info["source_hashes"].items():
        assert digest(ROOT/name)==checksum,name
    assert digest(DEFAULT)=="fd9007dafeb2657b2ac79dcc39a6cbad3134712b7f0b49c99d938f66b7ae2ea3"
    idfile=data/"split_test.txt"
    assert digest(idfile)=="47ff7ab509e68898e04135dda7c501a9ce56c36464b22dfa13cae99de91ef5e3"
    names=idfile.read_text(encoding="utf-8-sig").split()
    assert len(set(names))==len(names)==700
    assert not set(names).intersection(ids("train")+ids("validation"))
    folder=data/"test"/"test_images"
    assert all((folder/(s+'.jpg')).is_file() for s in names)
    net=load_abc("C")
    cfg=read(ROOT/"C.json")
    assert net.variant==net.group=="C" and not net.training and not any(p.requires_grad for p in net.parameters())
    assert net.policy==cfg["base"] and net.model.spec==cfg["r"] and net.model.plus.selection==cfg["plus"]
    assert net.model.plus.original.config==cfg["small"]
    print("C locked",cfg["epochs"],flush=True)
    dest=HERE/"C";out=dest/"predictions"
    dest.mkdir(exist_ok=False)
    for task in ["classification","detection","segmentation"]:(out/task).mkdir(parents=True)
    calls=[];raw=[];omitted=0
    hook=net.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
    t=time.monotonic()
    try:
        for i in range(0,len(names),4):
            chunk=names[i:i+4]
            batch=[preprocess(folder/(s+'.jpg'),512) for s in chunk]
            output=net(batch)
            for s,p,(_,geo) in zip(chunk,output,batch,strict=True):
                assert len(p["scores"])==len(p["boxes"])==len(p["labels"])<=100
                assert np.isfinite(p["boxes"]).all() and (p["boxes"][:,2:]>p["boxes"][:,:2]).all()
                assert np.all((0<=p['scores'])&(p['scores']<=1)) and p["mask"].max()<=20
                assert np.all((1<=p["labels"])&(p["labels"]<=20))
                np.testing.assert_array_equal(p["class_present"],p["class_probabilities"]>=net.policy["classification"]["thresholds"])
                omitted+=export_image(out,s,geo.original_size,p)
                raw.append({k:p[k] for k in ("scores","labels","boxes","class_probabilities","class_present")})
            if i%100==96:print(len(raw),"/700",round(time.monotonic()-t,1),"s",flush=True)
    finally:hook.remove()
    assert calls==[4]*175 and len(raw)==700
    for j,key in enumerate(NAMES):
        lines="".join(f"{n}  1\n" if d["class_present"][j] else f"{n} -1\n" for n,d in zip(names,raw,strict=True))
        (out/"classification"/(key+"_predictions.txt")).write_text(lines,encoding="utf-8",newline="\n")
    arrays={k:np.concatenate([r[k] for r in raw]) for k in ("boxes","labels","scores")}
    np.savez_compressed(dest/"raw.npz",ids=names,probs=np.stack([r["class_probabilities"] for r in raw]),
        counts=[len(r["scores"]) for r in raw],**arrays)
    with zipfile.ZipFile(dest/"predictions.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():z.write(p,p.relative_to(dest).as_posix())
    with zipfile.ZipFile(dest/"predictions.zip") as z:
        assert len(z.namelist())==1420 and z.testzip() is None
    assert digest(DEFAULT)==info["files"]["E21-ABC.pth"]
    log=dict(recipe="C",model="E21C-R",n_images=len(raw),backbone_images=sum(calls),batches=len(calls),
        skipped_degenerate_boxes=omitted,device=str(next(net.parameters()).device),precision="FP32",mode="joint",canvas=512,
        lock_sha256=digest(lock),checkpoint_sha256=digest(DEFAULT),config_sha256=digest(ROOT/"C.json"),
        ids_sha256=digest(idfile),package_sha256=digest(dest/"predictions.zip"),raw_sha256=digest(dest/"raw.npz"),
        elapsed_with_export=time.monotonic()-t)
    write(dest/"manifest.json",log)
    print(log)
if __name__=="__main__":run()
