"""Run the paired, six-epoch A0 detection-head experiment using the official YOLO26l cache."""
import argparse
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch


HERE=Path(__file__).resolve().parent
A0="c5f25c3175b0d5e323ee7d564cd6fac5300ffb5f651dbd4004557fa1e8e857a0"
TEACHER="9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
RULES="3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
SPLIT="c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
TRAIN="7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL="19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
SELECTIVE_STUDENT="733518f6112396891a920059a35f712160c345cccf37d1818e9a4e57aef5cf14"
ARMS={"A1":"A0_truth","A2":"A0_yolo_kd"}
EPOCHS=6
STEPS=158


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def id_hash(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def rows(path,ids):
    data={}
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for expected,line in zip(ids,f,strict=True):
            item=json.loads(line)
            check(item["id"]==expected and expected not in data,f"Unexpected cache ID in {path}")
            data[expected]=item
    return data


def time_left(deadline):
    if time.time()>=deadline:
        raise TimeoutError("The shared two-hour deadline was reached")


class TimedDataset:
    def __init__(self,ds,deadline):
        self.ds=ds
        self.deadline=deadline

    def __len__(self):
        return len(self.ds)

    def __getitem__(self,index):
        time_left(self.deadline)
        return self.ds[index]

    def __getattr__(self,key):
        return getattr(self.ds,key)


def changes(model,source,allowed,*,zero=False):
    current=model.state_dict()
    check(current.keys()==source.keys(),"Model tensor names changed")
    changed=[]
    for k,t in current.items():
        value=t.detach().cpu()
        check(value.dtype==source[k].dtype and value.shape==source[k].shape,f"Tensor layout changed: {k}")
        if not torch.equal(value,source[k]):
            check(not zero and k in allowed and bool(torch.isfinite(value).all()),f"Unexpected changed tensor: {k}")
            changed.append(k)
    if not zero:
        check(changed,"Training produced no parameter update")
    return changed


def plan_hash(student,ids,epoch):
    plan=[[ids[i],flip] for i,flip in student.epoch_plan(ids,42,epoch)]
    return hashlib.sha256(json.dumps(plan,separators=(",",":")).encode()).hexdigest()


def verify_history(history,arm,plans):
    check(len(history)<=EPOCHS,"Unexpected extra student epochs")
    for i,r in enumerate(history):
        check((r["epoch"],r["images"],r["optimizer_steps"],r["plan_sha256"])==(i+1,1258,STEPS,plans[i]),
              f"Wrong image/flip order or optimizer steps in {arm} epoch {i+1}")
        check(all(math.isfinite(x) for x in r["losses"].values()),"Nonfinite epoch loss")
        if arm=="A1":
            check(not r["counts"] and not any(k.startswith("kd_") for k in r["losses"]),
                  "Supervision-only branch received teacher signals")
        else:
            for name in ("cls","box"):
                check(0<=r["counts"]["kd_"+name+"_points"]<=r["counts"]["mask_"+name+"_points"] and
                      r["losses"]["kd_"+name]>=0,"Invalid actual selective KD counts or loss")


def run(args,state,publish):
    pilot=Path(os.environ["VOC_PILOT"]).resolve()
    selective=Path(os.environ["VOC_SELECTIVE"]).resolve()
    back=Path(os.environ["WSP_BASE_CODE"]).resolve()
    sys.path[:0]=[str(HERE),str(selective),str(pilot),str(back)]
    import run_wsp as w
    import student
    import cache
    import evidence
    import score
    import report_yolo_kd
    for module,base in ((student,selective),(cache,selective),(score,selective),(evidence,pilot)):
        check(Path(module.__file__).resolve().parent==base,f"Wrong imported module: {module.__file__}")
    check(sha(student.__file__)==SELECTIVE_STUDENT,"Wrong release of the original selective student")
    out=args.out
    deadline=state["deadline_unix"]
    time_left(deadline)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    check(torch.cuda.is_available(),"CUDA is required for the controlled student run")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

    source_path=pilot.parent/"wsp_mix_20261206_v1/winners/historical_head/winner.pth"
    check(sha(source_path)==A0 and sha(w.RULE_PATH/"overall_rules.py")==RULES,"A0 or joint rules changed")
    check(sha(args.split)==SPLIT,"Unexpected split file")
    split=read(args.split)
    train,val=w.split_ids(w.DATA,42,.8)
    check(train==split["train"] and val==split["validation"] and (len(train),len(val))==(1258,315)
          and len(set(train+val))==1573 and id_hash(train)==TRAIN and id_hash(val)==VAL,"Wrong ordered data split")
    teacher_file=out/"teacher_cache.jsonl.gz"
    teacher_meta=read(out/"teacher_cache.json")
    s=teacher_meta["source"]
    check(s["teacher_sha256"]==s["weights_sha256"]==TEACHER and s["ids_sha256"]==TRAIN and s["split_sha256"]==SPLIT
          and sha(teacher_file)==teacher_meta["ledger_sha256"] and teacher_meta["qa"]["passed"] is True,
          "Teacher provenance or native parity QA differs")
    coverage=("images","gt","tiny_gt","crowded_gt","target_gt")
    check(tuple(teacher_meta["stats"][k] for k in coverage)==(1258,2620,237,634,792),"Teacher GT coverage differs")
    code={Path(m.__file__).name:sha(m.__file__) for m in (student,cache,score,evidence,w,report_yolo_kd)}
    code[Path(__file__).name]=sha(__file__)
    provenance=dict(start_sha256=A0,teacher_sha256=TEACHER,teacher_cache_sha256=teacher_meta["ledger_sha256"],
                    split_sha256=SPLIT,rules_sha256=RULES,code=code)
    check(state.get("provenance",provenance)==provenance,"Cannot resume with different weights, code, rules or data")
    publish("checking_inputs",provenance=provenance,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    cp=w.load_checkpoint(source_path)
    cfg=cp["args"]
    check(cp["joint_recipe"]==w.RULE and [cfg[k] for k in ("canvas","class_threshold","score_threshold","nms_iou")]
          ==[512,.5,.05,.6],"A0 inference parameters differ")
    source=cp["model"]
    model=w.checked_model(source)
    allowed={k for k,_ in model.named_parameters() if k.startswith("heads.detection.") and k!="heads.detection.scales"}
    check(allowed and "heads.detection.scales" in source,"Missing FCOS detection parameters")
    training=TimedDataset(w.VOCMultiTask(w.DATA,train,False,canvas=512,with_original=True),deadline)
    src=dict(student_sha256=A0,teacher_cache_sha256=teacher_meta["ledger_sha256"],ids_sha256=TRAIN,
             cache_code_sha256=code["cache.py"])
    cache_path=out/"A0_cache.jsonl.gz"
    receipt=out/"A0_cache.json"
    if receipt.is_file():
        m=read(receipt)
        check(m["source"]==src and sha(cache_path)==m["ledger_sha256"],"A0 mask cache provenance differs")
        masked=rows(cache_path,train)
    else:
        publish("building_A0_cache")
        shared=rows(teacher_file,train)
        masked,stats=cache.build_student_cache(model,training,train,shared,path=cache_path,batch_size=4)
        del shared
        m=dict(source=src,ledger_sha256=sha(cache_path),stats=stats)
        check(list(masked)==train,"Incomplete A0 mask cache")
        write(receipt,m)
    check(cache.summarize(masked)==m["stats"] and tuple(m["stats"][k] for k in coverage)==(1258,2620,237,634,792),
          "A0 score/mask counts differ")
    view_counts=m["stats"]["by_view"].values()
    static={k:sum(v["distill_"+k+"_points"] for v in view_counts) for k in ("cls","box")}
    if not any(static.values()):
        publish("no_signal",static_kd_points=static,A0_cache_sha256=m["ledger_sha256"])
        return
    changes(model,source,allowed,zero=True)
    directory=out/"training"
    def train_arm(arm,epoch,batch,profiling=False):
        time_left(deadline)
        model.load_state_dict(source,strict=True)
        model.eval().requires_grad_(False)
        return student.run_student(model,training,train,arm,masked if arm=="A2" else None,directory,
                                   epochs=epoch,batch_size=batch,effective_batch=8,seed=42,source_sha256=A0,
                                   cache_sha256=m["ledger_sha256"] if arm=="A2" else None,
                                   profile_steps=8 if profiling else None,deadline_unix=deadline,
                                   targeted_loss=student.selective_distillation_losses)

    config_file=out/"training_config.json"
    if config_file.exists():
        config=read(config_file)
        check(config["provenance"]==provenance and config["A0_cache_sha256"]==m["ledger_sha256"] and
              config["epochs"]==6 and config["effective_batch"]==8 and config["physical_batch"] in (4,2,1),
              "Training protocol changed")
    else:
        for batch in (4,2,1):
            publish("profiling",physical_batch=batch,static_kd_points=static)
            profiles={}
            try:
                for arm,name in ARMS.items():
                    p=train_arm(arm,1,batch,profiling=True)
                    if p["status"]=="deadline":
                        raise TimeoutError("Profiling reached the shared deadline")
                    check(p["status"]=="profiled" and p["optimizer_steps"]==8 and p["images"]==64,
                          "Warm-up profile did not complete all eight steps")
                    changes(model,source,allowed,zero=True)
                    check(not model.training and not any(x.requires_grad for x in model.parameters()),
                          "Profile failed to restore module or gradient flags")
                    profiles[name]=p
            except torch.cuda.OutOfMemoryError:
                if batch==1:
                    raise
            if len(profiles)==2:
                break
            gc.collect()
            torch.cuda.empty_cache()
        config=dict(epochs=6,physical_batch=batch,effective_batch=8,seed=42,precision="FP32",steps_per_epoch=STEPS,
                    optimizer_steps_per_arm=948,profile=profiles,provenance=provenance,A0_cache_sha256=m["ledger_sha256"],
                    profiled_seconds_per_epoch={k:r["seconds_per_step"]*STEPS for k,r in profiles.items()})
        write(config_file,config)
    batch=config["physical_batch"]
    plans=[plan_hash(student,train,e) for e in range(1,EPOCHS+1)]
    def load_arm(arm):
        checkpoint=directory/arm/"resume.pth"
        if not checkpoint.is_file():
            return None
        saved=w.load_checkpoint(checkpoint)
        check(saved["protocol"]==config["profile"][ARMS[arm]]["protocol"] and saved["epoch"]==len(saved["history"]),
              "Resume protocol or epoch differs")
        verify_history(saved["history"],arm,plans)
        check(torch.equal(saved["detection"]["scales"],source["heads.detection.scales"]),"Frozen scales changed")
        return saved

    history={}
    for arm,name in ARMS.items():
        saved=load_arm(arm)
        history[name]=saved["history"] if saved else []
        del saved
    for epoch in range(1,EPOCHS+1):
        for arm,name in ARMS.items():
            if len(history[name])>=epoch:
                continue
            publish("training",arm=name,epoch=epoch,static_kd_points=static)
            result=train_arm(arm,epoch,batch)
            if result["status"]=="deadline":
                raise TimeoutError(f"Training paused at the last complete epoch for {name}")
            check(result["status"]=="complete" and result["completed_epochs"]==epoch
                  and result["invocation_optimizer_steps"]==STEPS,"Student did not complete exactly one epoch")
            verify_history(result["history"],arm,plans)
            changes(model,source,allowed)
            history[name]=result["history"]
            write(out/"training_history.json",history)
            print("YOLO26_KD_EPOCH",name,json.dumps(history[name][-1]),flush=True)
    check(all(sum(r["optimizer_steps"] for r in h)==948 for h in history.values()),"Expected 948 steps in each arm")
    signals={k:sum(r["counts"]["kd_"+k+"_points"] for r in history["A0_yolo_kd"]) for k in ("cls","box")}
    check(any(signals.values()),"Both dynamic KD signals were zero across six epochs")
    write(out/"training_history.json",history)
    del masked
    gc.collect()
    proof={}
    folder=out/"checkpoints"
    folder.mkdir(exist_ok=True)
    for arm,name in ARMS.items():
        time_left(deadline)
        saved=load_arm(arm)
        model.load_state_dict(source,strict=True)
        model.heads.detection.load_state_dict(saved["detection"],strict=True)
        changed=changes(model,source,allowed)
        metadata=dict(arm=name,start_sha256=A0,student_epochs=EPOCHS,optimizer_steps=948,seed=42,
                      teacher_sha256=TEACHER if arm=="A2" else None,
                      cache_sha256=m["ledger_sha256"] if arm=="A2" else None,
                      changed_tensors=changed,joint_recipe=w.RULE,args=cfg,epoch=cp["epoch"])
        dest=folder/(name+".pth")
        if not dest.is_file():
            tmp=dest.with_suffix(".partial")
            torch.save({**metadata,"model":{k:x.detach().cpu() for k,x in model.state_dict().items()}},tmp)
            tmp.replace(dest)
        exported=w.load_checkpoint(dest)
        check(all(exported.get(k)==v for k,v in metadata.items()),"Exported checkpoint metadata mismatch")
        changes(model,exported["model"],allowed,zero=True)
        proof[name]=dict(checkpoint_sha256=sha(dest),changed_tensors=changed,
                         frozen_tensors_verified=len(source)-len(allowed),trainable_tensors=len(allowed),
                         unchanged_trainable_tensors=len(allowed)-len(changed),start_sha256=A0,
                         scales_unchanged=True,all_parameters_and_buffers_checked=True)
        del exported,saved
    check(proof["A0_truth"]["checkpoint_sha256"]!=proof["A0_yolo_kd"]["checkpoint_sha256"],"Identical checkpoint files")
    control=w.load_checkpoint(folder/"A0_truth.pth")["model"]
    check(any(not torch.equal(control[k],model.state_dict()[k].detach().cpu()) for k in allowed),
          "Distilled model parameters equal the supervised control")
    del control
    write(out/"frozen_proof.json",proof)
    validation=TimedDataset(w.VOCMultiTask(w.DATA,val,False,canvas=512,with_original=True),deadline)
    for name in ("A0_base",*ARMS.values()):
        time_left(deadline)
        digest=A0 if name=="A0_base" else proof[name]["checkpoint_sha256"]
        record=out/"score"/(name+".json")
        ledger=out/"score"/(name+".jsonl.gz")
        if record.is_file() and ledger.is_file():
            prior=read(record)
            if (prior["ids_sha256"]==VAL and prior["images"]==315 and prior["checkpoint_sha256"]==digest
                    and prior["ledger_sha256"]==sha(ledger)):
                continue
        publish("evaluating",arm=name)
        weights=source if name=="A0_base" else w.load_checkpoint(folder/(name+".pth"))["model"]
        model.load_state_dict(weights,strict=True)
        del weights
        score.score_one(model.eval(),validation,cfg,val,name,out,checkpoint_sha256=digest)
    time_left(deadline)
    report_yolo_kd.finish(out)
    publish("complete",common_epochs=6,optimizer_steps_per_arm=948,actual_kd_points=signals,
            checkpoint_sha256={k:v["checkpoint_sha256"] for k,v in proof.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--split",type=Path,required=True)
    parser.add_argument("--deadline-unix",type=float,required=True)
    args=parser.parse_args()
    check(math.isfinite(args.deadline_unix),"Invalid shared deadline")
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    state_file=args.out/"state.json"
    if state_file.exists():
        state=read(state_file)
    else:
        check(not (args.out/"training").exists(),"Unattributed prior training checkpoints")
        state={"start_unix":time.time()}
    state["deadline_unix"]=min(args.deadline_unix,state.get("deadline_unix",state["start_unix"]+7200))
    def publish(status,**fields):
        state.update(status=status,updated_unix=time.time(),**fields)
        write(state_file,state)
        print("YOLO26_KD",status,json.dumps(fields,ensure_ascii=False),flush=True)
    try:
        run(args,state,publish)
    except TimeoutError as e:
        publish("paused_deadline",last_stage=state.get("status"),reason=str(e))
        raise SystemExit(75) from e
    except Exception as e:
        publish("error",last_stage=state.get("status"),reason=f"{type(e).__name__}: {e}")
        raise


if __name__=="__main__":
    main()
