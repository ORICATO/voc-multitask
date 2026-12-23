"""Pair six-epoch C3/FCOS training runs from the same A0 using all-target YOLO26 teacher masks."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import torch


HERE=Path(__file__).resolve().parent
ARMS={"A1":"A0_c3_truth","A2":"A0_c3_full_yolo"}


def modules():
    pilot=Path(os.environ["VOC_PILOT"]).resolve()
    selective=Path(os.environ["VOC_SELECTIVE"]).resolve()
    old_dir=Path(os.environ["VOC_YOLO_KD"]).resolve()
    back=Path(os.environ["WSP_BASE_CODE"]).resolve()
    sys.path[:0]=[str(HERE),str(old_dir),str(selective),str(pilot),str(back)]
    import run_yolo_kd as old
    import run_wsp as w
    import student
    import backbone_student as fit
    import full_cache
    import report_full_kd as report
    for mod,folder in ((old,old_dir),(student,selective),(w,back),(fit,HERE),(full_cache,HERE),(report,HERE)):
        old.check(Path(mod.__file__).resolve().parent==folder,f"Wrong module import: {mod.__file__}")
    return old,student,w,fit,full_cache,report


def run(args,state,publish,deps):
    old,student,w,fit,full_cache,report=deps
    out=args.out
    deadline=state["deadline_unix"]
    old.time_left(deadline)
    old.check(torch.cuda.is_available(),"CUDA is required for the controlled experiment")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    previous=old.read(args.prior/"state.json")
    prev=previous["provenance"]
    old.check(previous["status"]=="complete" and prev["start_sha256"]==old.A0 and
              prev["teacher_sha256"]==old.TEACHER and prev["split_sha256"]==old.SPLIT and prev["rules_sha256"]==old.RULES
              and old.sha(old.__file__)==prev["code"]["run_yolo_kd.py"] and
              old.sha(student.__file__)==old.SELECTIVE_STUDENT,"Prior run source or student identity differs")
    old.check(old.sha(args.split)==old.SPLIT and old.sha(w.RULE_PATH/"overall_rules.py")==old.RULES,
              "Unexpected course split or joint rules")
    train,val=w.split_ids(w.DATA,42,.8)
    split=old.read(args.split)
    old.check(train==split["train"] and val==split["validation"] and len(set(train+val))==1573 and
              (len(train),len(val))==(1258,315) and old.id_hash(train)==old.TRAIN and old.id_hash(val)==old.VAL,
              "Course split IDs differ")
    source_path=Path(os.environ["VOC_PILOT"]).resolve().parent/"wsp_mix_20261206_v1/winners/historical_head/winner.pth"
    old.check(old.sha(source_path)==old.A0,"Wrong initial A0 weights")
    receipt=old.read(args.prior/"yolo26_kd_completion.json")
    old.check(receipt["status"]=="complete" and receipt["teacher_sha256"]==old.TEACHER
              and receipt["teacher_cache_sha256"]==prev["teacher_cache_sha256"] and
              receipt["summary_sha256"]==old.sha(args.prior/"yolo26_kd_summary.json"),
              "Previous detection-head-only experiment cannot be authenticated")
    publish("remasking_training_cache")
    masked,meta=full_cache.load_or_build(args.prior,args.split,out)
    stats=meta["stats"]
    original=old.read(args.prior/"A0_cache.json")
    old.check(list(masked)==train and stats["images"]==1258 and stats["gt"]==stats["target_gt"]==2620
              and meta["source"]["ledger_sha256"]==original["ledger_sha256"]
              and original["source"]["teacher_cache_sha256"]==prev["teacher_cache_sha256"]
              and meta["ledger_sha256"]==old.sha(out/"A0_full_cache.jsonl.gz"),
              "Incomplete entirely remasked training cache")
    static={k:sum(v["distill_"+k+"_points"] for v in stats["by_view"].values()) for k in ("cls","box")}
    code={Path(m.__file__).name:old.sha(m.__file__) for m in deps}
    code[Path(__file__).name]=old.sha(__file__)
    provenance=dict(start_sha256=old.A0,teacher_sha256=old.TEACHER,teacher_cache_sha256=prev["teacher_cache_sha256"],
                    prior_A0_cache_sha256=original["ledger_sha256"],A0_full_cache_sha256=meta["ledger_sha256"],
                    prior_summary_sha256=receipt["summary_sha256"],split_sha256=old.SPLIT,rules_sha256=old.RULES,code=code)
    old.check(state.get("provenance",provenance)==provenance,"Cannot resume with different code, weights or evidence")
    publish("checking_inputs",provenance=provenance,static_kd_points=static,
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if not any(static.values()):
        raise ValueError("No static selective supervision in the all-target cache")
    cp=w.load_checkpoint(source_path)
    source,cfg=cp["model"],cp["args"]
    old.check(cp["joint_recipe"]==w.RULE and [cfg[k] for k in ("canvas","class_threshold","score_threshold","nms_iou")]
              ==[512,.5,.05,.6],"A0 scoring configuration differs")
    model=w.checked_model(source)
    head,block=fit.groups(model)
    allowed=head.keys()|block.keys()
    directory=out/"training"
    ds=old.TimedDataset(w.VOCMultiTask(w.DATA,train,False,canvas=512,with_original=True),deadline)
    plans=[old.plan_hash(student,train,e) for e in range(1,7)]

    def protocol(arm,batch,rematerialize):
        return dict(arm=arm,start_sha256=old.A0,provenance=provenance,
                    cache_sha256=meta["ledger_sha256"] if arm=="A2" else None,
                    train_ids_sha256=old.TRAIN,seed=42,physical_batch=batch,effective_batch=8,canvas=512,
                    precision="FP32",optimizer="AdamW",lr_head=5e-5,lr_c3=5e-6,weight_decay=.01,
                    epochs=6,steps_per_epoch=158,c3=fit.C3.rstrip("."),c3_tensors=len(block),
                    c3_parameters=sum(p.numel() for p in block.values()),head_tensors=len(head),
                    checkpoint_downstream=rematerialize,backbone_mode="eval",
                    native_objective="FCOS focal + GIoU + centerness",
                    kd_spec=student.selective_distillation_losses.protocol,temperature=2.,cls_kd_weight=.25,box_kd_weight=.25)

    def fit_arm(arm,epoch,p,profile=False):
        old.time_left(deadline)
        model.load_state_dict(source,strict=True)
        return fit.one_epoch(model,ds,train,arm,masked if arm=="A2" else None,directory,p,epoch,
                             plans[epoch-1],deadline,student,old,profile_steps=8 if profile else None)

    config_path=out/"training_config.json"
    if config_path.is_file():
        config=old.read(config_path)
        old.check(config["provenance"]==provenance and config["epochs"]==6 and config["effective_batch"]==8,
                  "Saved training configuration differs")
    else:
        for batch,rematerialize in ((4,False),(2,False),(1,False),(1,True)):
            publish("profiling",physical_batch=batch,checkpoint_downstream=rematerialize)
            profiles={}
            try:
                for arm,name in ARMS.items():
                    p=fit_arm(arm,1,protocol(arm,batch,rematerialize),True)
                    old.check(p["status"]=="profiled" and p["optimizer_steps"]==8 and p["images"]==64,
                              "Incomplete eight-step paired profile")
                    old.changes(model,source,allowed,zero=True)
                    old.check(not any(x.requires_grad for x in model.parameters()) and not any(m.training for m in model.modules()),
                              "Profile did not restore the full model")
                    profiles[name]=p
            except torch.cuda.OutOfMemoryError:
                if rematerialize:
                    raise
            if len(profiles)==2:
                break
            gc.collect()
            torch.cuda.empty_cache()
        estimates={k:r["seconds_per_step"]*158 for k,r in profiles.items()}
        config=dict(epochs=6,optimizer_steps_per_arm=948,physical_batch=batch,effective_batch=8,seed=42,
                    lr_head=5e-5,lr_c3=5e-6,weight_decay=.01,precision="FP32",checkpoint_downstream=rematerialize,
                    profile=profiles,profiled_seconds_per_epoch=estimates,provenance=provenance)
        old.write(config_path,config)
    batch=config["physical_batch"]
    remat=config["checkpoint_downstream"]
    protocols={arm:protocol(arm,batch,remat) for arm in ARMS}
    for arm,name in ARMS.items():
        old.check(config["profile"][name]["protocol"]==protocols[arm],"Saved profile protocol mismatch")
    def saved(arm):
        p=directory/arm/"resume.pth"
        if not p.is_file():
            return None
        s=fit.old_checkpoint(p)
        old.check(s["protocol"]==protocols[arm] and len(s["history"])==s["epoch"],"Incorrect resume state")
        old.verify_history(s["history"],arm,plans)
        old.check(torch.equal(s["detection"]["scales"],source["heads.detection.scales"]),"Saved scales differ")
        return s
    history={}
    for arm,name in ARMS.items():
        s=saved(arm)
        history[name]=s["history"] if s else []
        del s
    remaining=sum(config["profiled_seconds_per_epoch"][name]*(6-len(h)) for name,h in history.items())
    available=deadline-time.time()
    if remaining>available:
        publish("profile_budget_insufficient",planned_epochs=6,estimated_remaining_training_s=remaining,
                available_seconds=available,completed_epochs={k:len(v) for k,v in history.items()})
        raise SystemExit(75)
    publish("training_locked",planned_epochs=6,physical_batch=batch,
            estimated_remaining_training_s=remaining,available_seconds=available)
    for epoch in range(1,7):
        for arm,name in ARMS.items():
            if len(history[name])>=epoch:
                continue
            publish("training",arm=name,epoch=epoch)
            row=fit_arm(arm,epoch,protocols[arm])
            history[name].append(row)
            old.verify_history(history[name],arm,plans)
            fit.delta_check(model,source,allowed,old)
            old.write(out/"training_history.json",history)
            print("FULL_KD_EPOCH",name,json.dumps(row),flush=True)
    old.check(all(sum(r["optimizer_steps"] for r in h)==948 for h in history.values()),"Expected 948 steps per arm")
    old.write(out/"training_history.json",history)
    signal={k:sum(r["counts"]["kd_"+k+"_points"] for r in history["A0_c3_full_yolo"]) for k in ("cls","box")}
    old.check(any(signal.values()),"Dynamic KD supervision was empty")
    del masked
    gc.collect()
    proof={}
    folder=out/"checkpoints"
    folder.mkdir(exist_ok=True)
    for arm,name in ARMS.items():
        old.time_left(deadline)
        s=saved(arm)
        model.load_state_dict(source,strict=True)
        fit.restore(model,s)
        changed=fit.delta_check(model,source,allowed,old)
        metadata=dict(arm=name,start_sha256=old.A0,student_epochs=6,optimizer_steps=948,seed=42,
                      teacher_sha256=old.TEACHER if arm=="A2" else None,cache_sha256=protocols[arm]["cache_sha256"],
                      changed_tensors=changed,c3=fit.C3.rstrip("."),joint_recipe=w.RULE,args=cfg,epoch=cp["epoch"])
        dest=folder/(name+".pth")
        if not dest.is_file():
            student._save({**metadata,"model":{k:x.detach().cpu() for k,x in model.state_dict().items()}},dest)
        export=w.load_checkpoint(dest)
        old.check(all(export.get(k)==v for k,v in metadata.items()),"Different checkpoint metadata")
        old.changes(model,export["model"],allowed,zero=True)
        proof[name]=dict(checkpoint_sha256=old.sha(dest),changed_tensors=changed,
                         changed_backbone_tensors=[k for k in changed if k.startswith(fit.C3)],
                         changed_head_tensors=[k for k in changed if k.startswith(fit.DET)],
                         trainable_tensors=len(allowed),frozen_tensors_verified=len(source)-len(allowed),
                         c3_trainable_tensors=len(block),c3_trainable_parameters=540928,start_sha256=old.A0,
                         scales_unchanged=True,classification_head_unchanged=True,segmentation_head_unchanged=True,
                         all_parameters_and_buffers_checked=True)
        del s,export
    control=w.load_checkpoint(folder/"A0_c3_truth.pth")["model"]
    for subset in (head,block):
        old.check(any(not torch.equal(control[k],model.state_dict()[k].detach().cpu()) for k in subset),
                  "The two arms ended with identical C3 or head parameters")
    del control
    old.write(out/"frozen_proof.json",proof)
    validation=old.TimedDataset(w.VOCMultiTask(w.DATA,val,False,canvas=512,with_original=True),deadline)
    for name in ("A0_base",*ARMS.values()):
        old.time_left(deadline)
        digest=old.A0 if name=="A0_base" else proof[name]["checkpoint_sha256"]
        record=out/"score"/(name+".json")
        ledger=out/"score"/(name+".jsonl.gz")
        if record.is_file() and ledger.is_file():
            r=old.read(record)
            if r["checkpoint_sha256"]==digest and r["ids_sha256"]==old.VAL and r["images"]==315 and r["ledger_sha256"]==old.sha(ledger):
                continue
        publish("evaluating",arm=name)
        weights=source if name=="A0_base" else w.load_checkpoint(folder/(name+".pth"))["model"]
        model.load_state_dict(weights,strict=True)
        del weights
        report.score_one(model.eval(),validation,cfg,val,name,out,checkpoint_sha256=digest)
    old.time_left(deadline)
    report.finish(out,args.prior)
    publish("complete",common_epochs=6,optimizer_steps_per_arm=948,actual_kd_points=signal,
            checkpoint_sha256={k:v["checkpoint_sha256"] for k,v in proof.items()})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("out","prior","split"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--deadline-unix",type=float,required=True)
    args=cli.parse_args()
    deps=modules()
    old=deps[0]
    args.out=args.out.resolve()
    args.prior=args.prior.resolve(strict=True)
    old.check(args.out!=args.prior and not args.out.is_relative_to(args.prior),"Use an independent output directory")
    old.check(math.isfinite(args.deadline_unix),"Invalid shared deadline")
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/"state.json"
    if path.exists():
        state=old.read(path)
    else:
        old.check(not (args.out/"training").exists(),"Unattributed previous training directory")
        state={"start_unix":time.time()}
    state["deadline_unix"]=min(args.deadline_unix,state.get("deadline_unix",state["start_unix"]+7200))
    def publish(status,**fields):
        state.update(status=status,updated_unix=time.time(),**fields)
        old.write(path,state)
        print("FULL_KD",status,json.dumps(fields,ensure_ascii=False),flush=True)
    try:
        run(args,state,publish,deps)
    except TimeoutError as e:
        publish("paused_deadline",failed_stage=state.get("status"),reason=str(e))
        raise SystemExit(75) from e
    except Exception as e:
        publish("error",failed_stage=state.get("status"),reason=f"{type(e).__name__}: {e}")
        raise


if __name__=="__main__":
    main()
