"""Paired, locked validation. Score the three arms and fixed diagnostic stages once, on exactly 315 images."""
import argparse,time,os
from pathlib import Path
import numpy as np
import torch
from abc_model import REF,REF_SHA,setup,base_compare,unified,cloned,blocks,MultiTaskModel,build_backbone,MultiTaskHeads
from deploy import DEFAULT,build,unpack,state_hash
from final_lock import LOCK,verify
from settings import ROOT,read,write,digest,ids,original_policy
from rstudy import protocol
from score_abc import accumulate,save_csv

def reference(device):
    assert digest(REF)==REF_SHA
    state=torch.load(REF,weights_only=True,map_location="cpu")
    assert state["original"]==original_policy()
    meta=dict(base=state["original"],small=state["auxiliary"],r=state["selection"],plus=state["plus_selection"])
    n=cloned(MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads()),blocks(),meta)
    n.load_state_dict(state['model'],strict=True)
    return n.to(device).eval().requires_grad_(False)

def extended(n,name):
    bb=n.plus.original.student.backbone
    return [(bb,lambda b:{name+"_S":n.plus.original(b)}),
        (bb,lambda b:{name+"_Plus":n.plus(b,"S+")}),
        (bb,lambda b:{name:n(b,"R")})]
def initial(n,policies,prefix=''):
    raw=n.plus.original.student
    def call(batch):
        outs=base_compare(raw,batch,policies)
        return {prefix+k:v for k,v in outs.items()}
    return (raw.backbone,call)

def load_np(folder,k):
    with np.load(folder/(k+".npz"),allow_pickle=False) as g:
        assert g['ids'].tolist()==ids('validation')
        return {name:g[name] for name in g.files if name!='ids'}

def checks(folder,rep):
    metadata=[]
    def same(a,b,fields):
        first=load_np(folder,a);second=load_np(folder,b)
        for k in fields:np.testing.assert_array_equal(first[k],second[k],err_msg=a+" "+b+" "+k)
        metadata.append(dict(first=a,second=b,identical=fields))
    for k in ["A","C0","V_A"]:
        same(k,k+"_shared",["probabilities","boxes","scores","labels","counts","cm"])
    for k,base in [('B','A'),('C','C0'),('V_R','V_A')]:
        for suffix in ("_S","_Plus",""):
            same(k+suffix,base,["classification","probabilities"])
        same(k+"_S",base,["cm"])
    same("F","A",["classification","probabilities"])
    # Aggregate development comparisons may have minor GPU rounding due to batching.
    diff={}
    early=read(ROOT/'开发'/'AB'/'scores.json')["scores"]
    for k,sc in early.items():diff[k]=sc["development"]
    diff["C0"]=read(ROOT/"C0_dev.json")
    for k,path in [("C_S","S"),("C_Plus","Plus"),("C","C")]:diff[k]=read(ROOT/(path+".json"))["development"]
    changes={}
    for k,base in diff.items():
        changes[k]={m:rep[k]['development'][m]-v for m,v in base.items() if m in rep[k]['development']}
    assert all(abs(q)<1e-5 for x in changes.values() for q in x.values()),changes
    refs={}
    ref_file=REF.parent/"评估"/"final.json"
    if ref_file.is_file():
        old=read(ref_file)
        assert old["checkpoint"]==REF_SHA
        for key,source in (("V_R","R"),("V_R_Plus","S+")):
            for field in ("AP50","AP75","mIoU","mean","macro_f1","integer_mean"):
                gap=rep[key]["validation"][field]-old["scores"][source]["validation"][field]
                assert abs(gap)<1.e-6,(key,field,gap)
                refs[key+"_"+field]=gap
    write(folder/"checks.json",dict(invariants=metadata,changes_vs_dev=changes,reference_differences=refs,
        lock=digest(LOCK),bundle=digest(DEFAULT),training_disjoint=True))
    print("Validated",len(metadata),"paired invariants, max dev metric difference",max(abs(q) for x in changes.values() for q in x.values()))

def run(folder):
    protocol();setup();verify()
    state=unpack(DEFAULT)
    device="cuda" if torch.cuda.is_available() else "cpu"
    b=build(state,"B",device);c=build(state,"C",device);f=build(state,"F",device)
    v=reference(device)
    assert all(torch.equal(x,y) for x,y in zip(b.plus.original.student.parameters(),c.plus.original.student.parameters(),strict=True))
    a=state['plans']['B']['base'];c0=state['plans']['C']['base']
    methods=[initial(b,dict(A_shared=unified(a),A=a,C0_shared=unified(c0),C0=c0))]
    methods+=extended(b,'B')+extended(c,'C')
    methods.append((f.plus.original.student.backbone,lambda batch:{"F":f(batch,"R")}))
    methods+=[initial(v,dict(A_shared=unified(a),A=a),'V_')]+extended(v,"V_R")
    rep,_=accumulate("validation",methods,folder,store=True)
    checks(folder,rep)
    save_csv(folder/"metrics.csv",[dict(variant=k,split=part,**m) for k,parts in rep.items() for part,m in parts.items()])

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--out",type=Path,default=ROOT/"评估")
    run(arg.parse_args().out)
