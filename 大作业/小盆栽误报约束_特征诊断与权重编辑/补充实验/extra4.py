"""Second-stage development experiment. Open holdout predictions only after sealing a winner."""
import math
import os
import sys
from pathlib import Path

import torch
from torch.nn.functional import linear

HERE = Path(__file__).resolve().parent
FIRST = Path(os.environ["ROUND4_FIRST_DIR"]).resolve()
sys.path.insert(0,str(FIRST))
import run4 as r4
import spatial4

OUT = HERE/"output"
r4.OUT = OUT
READ = FIRST/"output"
W = r4.CLS+"weight"
B = r4.CLS+"bias"


def restore_sparse(item, state):
    p=READ/"candidate_patches"/(item["tag"]+".pt")
    assert r4.sha(p)==item["patch_sha256"]
    obj=torch.load(p,map_location="cpu",weights_only=True)
    assert obj["candidate"]==item["name"] and obj["source_sha256"]==r4.BASE_SHA
    result={}
    for k,s in obj["parameters"].items():
        t=state[k].clone()
        assert tuple(s["shape"])==tuple(t.shape)
        t.flatten()[s["indices"]]=s["values"]
        result[k]=t
    r4.verify_patch(state,result,"pool")
    return result


def norm_and_counts(patch,state):
    count={}
    squared=0.
    for k,t in patch.items():
        assert t.shape==state[k].shape and t.dtype==state[k].dtype and t.device.type=="cpu"
        assert bool(torch.isfinite(t).all())
        diff=t.double()-state[k].double()
        count[k]=int(torch.count_nonzero(diff))
        squared+=float(diff.square().sum())
    return math.sqrt(squared),count


def observe(model,cfg,dev,tag):
    # Keep batches (including the short last one) to repeat the original Linear
    # operator on exactly the original GPU input geometry for every bias setting.
    batches=[]
    hook=model.heads.classification.classifier.register_forward_pre_hook(
        lambda layer,args:batches.append(args[0].detach().clone()))
    try:
        rows,result=r4.measure(model,cfg,dev,tag)
    finally:
        hook.remove()
    assert sum(len(x) for x in batches)==len(dev)
    return rows,result,batches


def head_outputs(batches,weight,bias):
    weight=weight.to(device=batches[0].device)
    bias=bias.to(device=batches[0].device)
    logits=torch.cat([linear(x,weight,bias)[:,15] for x in batches])
    return logits.cpu().tolist(),logits.sigmoid().cpu().tolist()


def budget_bias(rows,logits,budget):
    assert len(rows)==len(logits)
    negatives=[(r["det"],v) for r,v in zip(rows,logits) if r["label"]==-1]
    mandatory=sum(det>=.5 for det,_ in negatives)
    scores=sorted((z for det,z in negatives if det<.5),reverse=True)
    room=budget-mandatory
    info=dict(budget=budget,negative_count=len(negatives),detection_only_fp=mandatory,
              classifier_fp_slots=room,negative_scores=len(scores))
    if room<0:
        return None,info
    if not scores:
        cutoff=0.
    elif room==0:
        cutoff=scores[0]+max(1e-4,abs(scores[0])*1e-6)
    elif room>=len(scores):
        cutoff=scores[-1]-max(1e-4,abs(scores[-1])*1e-6)
    else:
        upper,lower=scores[room-1:room+1]
        info.update(last_allowed_logit=upper,first_excluded_logit=lower)
        if upper-lower<max(2e-5,abs(upper)*1e-6):
            cutoff=upper+max(1e-4,abs(upper)*1e-6)
        else:
            cutoff=(upper+lower)/2
    info["cutoff_before_bias_in_logit_units"]=cutoff
    return -cutoff,info


def rerow(rows,probs,tasks):
    updated=[]
    for row,p in zip(rows,probs):
        v=list(row["probs"])
        v[15]=p
        updated.append(dict(row,probs=v,prob=p,decision=p>=.5 or row["det"]>=.5))
    plant=r4.evaluation.metrics(updated,threshold=.5,detection=.5)
    assert plant.pop("decisions")==[r["decision"] for r in updated]
    t={k:tasks[k] for k in ("mAP50","mIoU")}
    t["macro_f1"]=plant["macro_f1"]
    t["mean"]=sum(t.values())/3
    return updated,dict(plant=plant,tasks=t)


def rank(c):
    p=c["plant"]
    return (-p["small_tp"],p["fp"],-p["tp"],c["norm"],c["name"])


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    prior=r4.read(READ/"selection.json")
    prior_final=r4.read(READ/"final.json")
    oldprotocol=r4.read(READ/"protocol.json")
    assert prior["route"]=="pool" and prior["selected"]=="baseline"
    assert prior_final["dev_success"] is False and prior_final["hold"] is None
    assert prior_final["selection_sha256"]==r4.sha(READ/"selection.json")
    weights=r4.ROOT/"best_epoch21_model.pth"
    split_file=r4.PREV/"results/split.json"
    assert r4.sha(weights)==oldprotocol["baseline_sha256"]==r4.BASE_SHA
    assert r4.sha(split_file)==oldprotocol["split_sha256"]=="59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a"
    splits=r4.read(split_file)
    dev,hold,cal=[splits[k] for k in ("dev","hold","train_calibration")]
    assert dev==oldprotocol["dev_ids"] and hold==oldprotocol["hold_ids"] and cal==oldprotocol["diagnostic_calibration_ids"]
    assert not set(dev).intersection(hold) and not (set(dev)|set(hold)).intersection(cal)
    assert len(dev)==157 and len(hold)==158 and len(cal)==119
    protocol=dict(started=r4.now(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),precision="FP32",
                  baseline_sha256=r4.BASE_SHA,split_sha256=r4.sha(split_file),dev_ids=dev,hold_ids=hold,
                  diagnostic_calibration_ids=cal,source={n:r4.sha(HERE/n) for n in ("extra4.py","spatial4.py")},
                  first_run=str(FIRST),first_selection_sha256=prior_final["selection_sha256"],
                  thresholds={"classification":.5,"detection":.5},
                  objective=oldprotocol["objective"],tie_break=oldprotocol["tie_break"],
                  calibration_rule="Only development negatives; reserve detection-only false positives and allocate remaining slots by midpoint in classifier logit units. Tied boundary is excluded.")
    r4.save(OUT/"protocol.json",protocol)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    checkpoint=torch.load(weights,map_location="cpu",weights_only=True)
    state,cfg=checkpoint["model"],checkpoint["args"]
    assert checkpoint["epoch"]==20 and cfg["class_threshold"]==.5
    model=r4.MultiTaskModel(r4.build_backbone(None,pretrained=False),r4.MultiTaskHeads()).float().cuda().eval().requires_grad_(False)
    model.load_state_dict(state,strict=True)
    baseline,ref,original_inputs=observe(model,cfg,dev,"dev_baseline")
    assert ref["plant"]==prior["baseline"]["plant"] and (ref["plant"]["small_tp"],ref["plant"]["fp"])==(2,4)
    assert [r["decision"] for r in baseline]==[r["decision"] for r in r4.read(READ/"dev_baseline_rows.json")]
    entries,patches,skipped=[],{},[]

    def entry(name,family,kind,patch,rows,result,source,delta=0.,calibration=None):
        assert name not in patches
        index=len(entries)
        tag=f"dev_edit_{index:02}"
        norm,counts=norm_and_counts(patch,state)
        result=dict(result,name=name,index=index,tag=tag,family=family,kind=kind,direction=name.split("__")[0],
                    source=source,bias_delta=delta,calibration=calibration,norm=norm,parameters=counts,
                    relative=r4.compare(rows,baseline))
        result["eligible"]=result["plant"]["fp"]<=ref["plant"]["fp"] and result["plant"]["small_tp"]>ref["plant"]["small_tp"]
        r4.save(OUT/(tag+"_rows.json"),rows)
        entries.append(result)
        patches[name]=patch
        print("EXTRA_SCORE",name,result["plant"]["small_tp"],result["plant"]["fp"],result["eligible"],flush=True)

    def consider(name,family,patch,rows,result,batches,source):
        assert [r["id"] for r in rows]==dev
        w,b=patch.get(W,state[W]),patch.get(B,state[B])
        z,probs=head_outputs(batches,w,b)
        assert max(abs(p-r["prob"]) for p,r in zip(probs,rows))<2e-5,(name,"raw head replay")
        entry(name,family,"original_bias",patch,rows,result,source)
        delta,info=budget_bias(rows,z,ref["plant"]["fp"])
        if delta is None:
            skipped.append(dict(name=name,reason="Detection alone exceeds the FP budget",**info))
            return
        new_b=b.clone()
        new_b[15]+=delta
        new_patch={**patch,B:new_b}
        _,prob=head_outputs(batches,w,new_b)
        new_rows,new_result=rerow(rows,prob,result["tasks"])
        if new_result["plant"]["fp"]>ref["plant"]["fp"]:
            # FP32 Linear may fuse the additive bias at a slightly different
            # rounding point. Move above the tied negative score with slack.
            safe=info.get("last_allowed_logit",info["cutoff_before_bias_in_logit_units"])
            new_b=b.clone()
            new_b[15]-=safe+max(.001,abs(safe)*1e-5)
            new_patch[B]=new_b
            _,prob=head_outputs(batches,w,new_b)
            new_rows,new_result=rerow(rows,prob,result["tasks"])
            info["rounding_guard"]=True
        assert new_result["plant"]["fp"]<=ref["plant"]["fp"]
        entry(name+"__budget",family,"dev_negative_bias",new_patch,new_rows,new_result,source,
              delta=float((new_b[15]-b[15]).item()),calibration=info)

    consider("baseline","baseline",{},baseline,ref,original_inputs,"original_epoch21")
    assert len(prior["candidates"])==12
    for expected,item in enumerate(prior["candidates"]):
        assert item["index"]==expected
        rowdata=r4.read(READ/(item["tag"]+"_rows.json"))
        patch=restore_sparse(item,state)
        result={k:item[k] for k in ("plant","tasks")}
        consider(item["name"],"head",patch,rowdata,result,original_inputs,
                 "first_stage_"+item["tag"]+"_"+item["patch_sha256"])
    proposals=spatial4.propose(model,cfg,r4.DATA,cal,"cuda")
    assert 0<len(proposals)<=6 and all(torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items())
    for index,(name,patch) in enumerate(proposals):
        assert patch and all(k.startswith("backbone.stages.3.blocks.2.mlp.") for k in patch)
        r4.copy_patch(model,patch)
        rows,result,batches=observe(model,cfg,dev,f"dev_spatial_{index:02}")
        consider(name,"spatial",patch,rows,result,batches,"train_calibration_C5_local")
        r4.copy_patch(model,{k:state[k] for k in patch})
    best=min((e for e in entries if e["eligible"]),key=rank,default=None)
    verified=None
    if best:
        # Compare actual full-network predictions when reconstructed from the
        # selected physical parameter tensors, before any holdout access.
        patch=patches[best["name"]]
        r4.copy_patch(model,patch)
        rows,verified=r4.measure(model,cfg,dev,"dev_verified")
        chosen=r4.read(OUT/(best["tag"]+"_rows.json"))
        assert [r["decision"] for r in rows]==[r["decision"] for r in chosen]
        assert verified["plant"]==best["plant"]
        assert max(abs(r["prob"]-b["prob"]) for r,b in zip(rows,chosen))<2e-5
        r4.copy_patch(model,{k:state[k] for k in patch})
    selected=best["name"] if best else "baseline"
    lock=dict(route="extra",baseline=ref,candidates=entries,skipped_bias=skipped,selected=selected,
              verified_development=verified,sealed_utc=r4.now())
    r4.save(OUT/"selection.json",lock)
    sealed=r4.sha(OUT/"selection.json")
    print("SEALED",selected,sealed,flush=True)
    final=dict(selection_sha256=sealed,dev_success=bool(best),checkpoint=None,hold=None)
    if best:
        selected_file=OUT/"extra_edited.pt"
        torch.save(dict(model={**state,**patches[selected]},args=cfg,candidate=selected,source_epoch=21,
                        source_sha256=r4.BASE_SHA),selected_file)
        layout=OUT/"selected_transfer.cpd"
        r4.make_layout(weights,selected_file,layout)
        final["checkpoint"]=dict(name=selected_file.name,layout=layout.name,sha256=r4.sha(selected_file))
        assert r4.sha(OUT/"selection.json")==sealed
        base_hold,holdref=r4.measure(model,cfg,hold,"hold_baseline")
        saved=torch.load(selected_file,map_location="cpu",weights_only=True)
        model.load_state_dict(saved["model"],strict=True)
        new_hold,score=r4.measure(model,cfg,hold,"hold_selected")
        final["hold"]=dict(baseline=holdref,selected=score,relative=r4.compare(new_hold,base_hold))
    final["finished"]=r4.now()
    r4.save(OUT/"final.json",final)
    print("EXTRA4_DONE",final["dev_success"],final["finished"],flush=True)


if __name__=="__main__":
    main()
