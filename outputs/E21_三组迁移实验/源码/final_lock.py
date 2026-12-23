"""Freeze all variants before any new review scoring. Does not read image labels."""
import json,shutil,csv
from copy import deepcopy
from pathlib import Path
import torch
from checkpoint_id import SHA256
from settings import ROOT,WORK,digest,WEIGHT,write,read,ids,original_policy
from abc_model import REF,REF_SHA,transfer,retrained,parameters
from deploy import PREFIX,FORMAT,DEFAULT,DELTA,state_hash,build,unpack
from rstudy import protocol,LISTS
from scale_score import models_for
LOCK=ROOT/"方案锁定.json"

def official(net):
    sub=net.plus
    return dict(base=sub.original.base,small=sub.original.config,
        plus=dict(primary="S+",plans={k:sub.selection["plans"][k] for k in ("S+","S")}),
        r=dict(primary="R",recipes={k:net.spec["recipes"][k] for k in ("R","S+","Det","Mask")}),
        epochs=dict(P2="p2_v2_16",roi=16,edge=12,pixel=20,dense=24,context=20,focus=20))
def fixed(b):
    meta=deepcopy(b)
    assert meta["base"]==original_policy()
    assert meta["small"]["method"]=="residual"
    meta["small"].update(source="p2_v2_16",ranking=models_for("p2_v2_16","residual"))
    return meta

def verify():
    assert digest(LOCK)==(ROOT/"方案锁定.sha256").read_text(encoding="ascii").strip()
    doc=read(LOCK)
    for k,h in doc["files"].items():assert digest(ROOT/k)==h,k
    assert doc["splits"]==LISTS and doc["student"]==SHA256 and doc["reference_r"]==REF_SHA
    return doc
def archive():
    protocol()
    assert not LOCK.exists()
    assert digest(WEIGHT)==SHA256 and digest(REF)==REF_SHA
    for name in ('S','Plus','C'):
        q=read(ROOT/(name+'.json'))
        assert q["body"]==SHA256 and q["train_sha"]==LISTS["train"] and q["dev_sha"]==LISTS["development"]
        assert all(digest(ROOT/f)==v for f,v in q["config_files"].items())
    assert read(ROOT/"C0_dev.json")["hash"]==digest(ROOT/"C0.json")
    c=read(ROOT/"C.json")
    assert c["base"]==read(ROOT/"C0.json")
    assert c["small"]==read(ROOT/"S.json")["small"] and c["plus"]==read(ROOT/"Plus.json")["plus"]
    stats={};hist=ROOT/"训练记录"
    for name,n in dict(p2_v1=16,p2_v2=24,roi=20,edge=12,pixel=20,dense=32,context=24,focus=20).items():
        folder=WORK/name
        train=read(folder/"train.json")
        if name=="edge":assert all(r["train_ids"]==LISTS["train"] and r["images"]==1258 for r in train["data"])
        else:
            assert train.get("train_ids_hash",train.get("train_ids_sha256"))==LISTS["train"]
            assert train["base"]==SHA256
        comp=read(folder/"complete.json")
        assert comp["epochs"]==train["epochs"]==n and train["seed"]==42
        with (folder/"history.csv").open(encoding="utf-8-sig") as src:
            rows=list(csv.DictReader(src))
            assert len(rows)==n and [int(r["epoch"]) for r in rows]==list(range(1,n+1))
        dest=hist/name;dest.mkdir(exist_ok=True,parents=True)
        for f in ("train.json","history.csv","complete.json"):shutil.copyfile(folder/f,dest/f)
        stats[name]=dict(epochs=n,steps=comp["steps"],seconds=comp.get("seconds",comp.get("elapsed")))
    cached={}
    for folder in ("train","jitter","development","base","semantic","pool/ref","dense16","ctx20","focus20"):
        split="train" if folder in ("train","jitter") else "development"
        idx={p.stem for p in (WORK/folder).glob("*.npz")}
        assert idx==set(ids(split)) and not idx.intersection(ids("review"))
        cached[folder]=dict(n=len(idx),split=split,review_overlap=len(idx.intersection(ids("review"))),matches_split=True)
    write(ROOT/"数据边界核验.json",dict(train_dev_overlap=0,train_review_overlap=0,dev_review_overlap=0,
        split_files=LISTS,verified_npz_folders=cached,before_review=True))
    bnet=transfer("cpu");b=official(bnet)
    f=fixed(b)
    models=dict(B=bnet,C=retrained("cpu",c),F=retrained("cpu",f))
    params=parameters(bnet);base=bnet.plus.original.student.state_dict()
    assert params["total"]==97225006
    extensions={};learned={}
    for mode,net in models.items():
        full=net.state_dict()
        assert parameters(net)==params
        assert all(torch.equal(full[PREFIX+k],v) for k,v in base.items())
        extra={k:v for k,v in full.items() if not k.startswith(PREFIX)}
        extensions[mode]=extra
        labels=("plus.original.aux.","plus.roi.","plus.edge.","plus.pixel.","extra.dense.","extra.context.","extra.focus.")
        learned[mode]={k:state_hash({s:v for s,v in extra.items() if s.startswith(k)}) for k in labels}
    for l in labels:assert learned["B"][l]!=learned["C"][l] and learned["B"][l]!=learned["F"][l],l
    plans=dict(B=b,C=c,F=f)
    write(ROOT/"全部部署配置.json",plans)
    for path,student in [(DEFAULT,base),(DELTA,{})]:
        assert not path.exists(),path
        bundle=dict(format=FORMAT,student=student,student_sha256=SHA256,plans=plans,extensions=extensions)
        temp=path.with_suffix(".pending")
        torch.save(bundle,temp);temp.replace(path)
        write(path.with_suffix(".sha256.json"),dict(sha256=digest(path),body_digest=state_hash(base),parameters=params,has_body=bool(student)))
        state=unpack(path)
        for k,m in models.items():
            copy=build(state,k,"cpu")
            assert state_hash(copy.state_dict())==state_hash(m.state_dict())
    evidence=list(ROOT.glob("*.json"))+list(ROOT.glob("*_ids.txt"))+[ROOT/"实验设计.md",DEFAULT,DELTA]+list(ROOT.glob("*_dev.csv"))+list(ROOT.glob("dev_*.csv"))
    evidence.extend([a for a in hist.rglob("*") if a.is_file()])
    evidence.extend([ROOT/"开发"/"AB"/"scores.json",ROOT/"开发"/"AB"/"image_hashes.csv"])
    source_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in (ROOT/"源码").rglob("*.py")}
    write(LOCK,dict(splits=LISTS,student=SHA256,reference_r=REF_SHA,files={p.relative_to(ROOT).as_posix():digest(p) for p in evidence},
        training=stats,modules=learned,params=params,source_hashes=source_hashes,groups=["J","A","B","C","F"],primary="C",review_opened_at_lock=False))
    (ROOT/"方案锁定.sha256").write_text(digest(LOCK)+"\n",encoding='ascii')
    verify()
    print("LOCKED",digest(LOCK),params,stats,flush=True)
if __name__=="__main__":archive()
