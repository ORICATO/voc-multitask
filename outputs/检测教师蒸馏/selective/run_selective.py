"""Reproduce the two starts and run four paired head-only training arms."""
import base64
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

import torch

HERE=Path(__file__).resolve().parent
BACK=Path(os.environ["WSP_BASE_CODE"])
PILOT=Path(os.environ["VOC_PILOT"])
sys.path.insert(0,str(BACK))
sys.path.append(str(PILOT))
import run_wsp as w
from evidence import cache_teacher
from teacher import Teacher
from run_pilot import WINNER, RULES, atomic_save
from student import run_student, selective_distillation_losses
from cache import build_student_cache, summarize as summarize_cache
from score import score_one, finish_scores

ROOT=HERE/"run"
FULL_TEACHER="6cd90287d2d2313c7ab5c808279bf77c6c76e7b32128fa537ac5f0245e2d51fa"
SPLIT="c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
VAL_IDS="19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
TRAIN_IDS="7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
GROUPS=("raw","A0")


def read(path):
    return json.loads(path.read_bytes())


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def check(condition,message):
    if not condition:
        raise ValueError(message)


def release():
    gc.collect()
    torch.cuda.empty_cache()


class Experiment:
    def __init__(self):
        ROOT.mkdir(exist_ok=True)
        self.file=ROOT/"state.json"
        self.state=read(self.file) if self.file.is_file() else {}
        self.state.setdefault("start_unix",time.time())
        self.state.setdefault("budget_seconds",21600)
        self.deadline=self.state["start_unix"]+self.state["budget_seconds"]

    def publish(self,status,**items):
        self.state.update(status=status,updated_unix=time.time(),**items)
        w.save_json(self.file,self.state)
        print("SELECTIVE",status,json.dumps(items,ensure_ascii=False),flush=True)

    def check_time(self,reserve=0):
        if time.time()+reserve>=self.deadline:
            raise TimeoutError("Six-hour experiment limit reached")

    def cached(self,name,ids,source,build):
        path=ROOT/f"{name}.jsonl.gz"
        receipt=ROOT/f"{name}.json"
        if path.is_file() and receipt.is_file():
            saved=read(receipt)
            check(saved["source"]==source and w.sha(path)==saved["ledger_sha256"],f"{name}: cache provenance changed")
            with gzip.open(path,"rt",encoding="utf-8") as f:
                data={r["id"]:r for r in map(json.loads,f)}
            check(list(data)==ids,f"{name}: ordered IDs differ")
            return data,saved
        self.check_time(45*60)
        data,stats=build(path)
        check(list(data)==ids and path.is_file(),f"{name}: incomplete cache")
        result={"source":source,"ledger_sha256":w.sha(path),"stats":stats}
        w.save_json(receipt,result)
        return data,result

    def run(self):
        check(torch.cuda.is_available(),"CUDA is required")
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        reader=PILOT/"run"
        teacher_file=reader/"full1258/epoch18.pth"
        paths={"raw":w.SOURCE,"A0":PILOT.parent/"wsp_mix_20261206_v1/winners/historical_head/winner.pth"}
        hashes={k:w.sha(paths[k]) for k in GROUPS}
        check(hashes=={"raw":w.EXPECTED_SHA,"A0":WINNER},"Student checkpoint digest mismatch")
        check(w.sha(teacher_file)==FULL_TEACHER,"Teacher checkpoint digest mismatch")
        check(w.sha(w.RULE_PATH/"overall_rules.py")==RULES,"Joint inference rules differ")
        split=reader/"split.json"
        check(w.sha(split)==SPLIT,"Unexpected source split")
        train,val=w.split_ids(w.DATA,42,.8)
        data=read(split)
        check(train==data["train"] and val==data["validation"] and len(train)==1258 and len(val)==315
              and len(set(train+val))==1573 and digest_ids(train)==TRAIN_IDS and digest_ids(val)==VAL_IDS,
              "Train and validation IDs differ from recorded split")
        cp={k:w.load_checkpoint(path) for k,path in paths.items()}
        cfg=cp["raw"]["args"]
        keys=("canvas","score_threshold","nms_iou","class_threshold")
        check(all(cp["A0"]["args"][k]==cfg[k] for k in keys) and cp["A0"]["joint_recipe"]==w.RULE,
              "Student inference contracts differ")
        check(cfg["canvas"]==512,"Unexpected input size")
        code={p.name:w.sha(p) for p in (HERE/"run_selective.py",HERE/"cache.py",HERE/"score.py",HERE/"student.py",
                                         PILOT/"evidence.py",PILOT/"teacher.py")}
        check(self.state.get("source_code",code)==code,"Source code changed during an existing run")
        self.publish("checking_inputs",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),teacher=FULL_TEACHER,
                     students=hashes,train_ids=TRAIN_IDS,validation_ids=VAL_IDS,source_code=code)
        training=w.VOCMultiTask(w.DATA,train,False,canvas=512,with_original=True)
        validation=w.VOCMultiTask(w.DATA,val,False,canvas=512,with_original=True)
        model=w.checked_model(cp["raw"]["model"])
        for start in GROUPS:
            self.check_time()
            self.publish("reference_evaluation",start=start)
            model.load_state_dict(cp[start]["model"],strict=True)
            score_one(model,validation,cfg,val,start+"_base",ROOT,checkpoint_sha256=hashes[start])
        del model
        release()

        def build_teacher(path):
            ds=w.VOCMultiTask(w.DATA,train,False,canvas=640,with_original=True)
            source=w.load_checkpoint(teacher_file)
            check(source["epoch"]==18 and source["config"]["train_images"]==1258
                  and source["config"]["train_ids_sha256"]==TRAIN_IDS and source["config"]["canvas"]==640,
                  "Unexpected teacher provenance")
            teacher=Teacher(pretrained=None).cuda().eval().requires_grad_(False)
            teacher.load_state_dict(source["model"],strict=True)
            try:
                rows=cache_teacher(teacher,ds,train,path=path,batch_size=4)
            finally:
                del teacher
                release()
            return rows,{"images":len(rows),"views_per_image":2}

        self.publish("building_teacher_cache")
        shared,shared_meta=self.cached("teacher_cache",train,
            {"teacher_sha256":FULL_TEACHER,"ids_sha256":TRAIN_IDS,"decoder_sha256":code["evidence.py"]},build_teacher)
        model=w.checked_model(cp["raw"]["model"])
        cache,meta={},{}
        for start in GROUPS:
            self.publish("building_student_cache",start=start)
            model.load_state_dict(cp[start]["model"],strict=True)
            cache[start],meta[start]=self.cached(start+"_cache",train,
                {"student_sha256":hashes[start],"teacher_cache_sha256":shared_meta["ledger_sha256"],
                 "ids_sha256":TRAIN_IDS,"cache_code_sha256":code["cache.py"]},
                lambda path:build_student_cache(model,training,train,shared,path=path,batch_size=4))
            check(meta[start]["stats"]==summarize_cache(cache[start]),"Cache totals cannot be replayed")
        del shared
        release()

        def has_signal(rows):
            return any(any(obj[rule].values()) for row in rows.values() for obj in row["instances"]
                       for rule in ("distill_cls","distill_box"))

        skipped=[start for start in GROUPS if not has_signal(cache[start])]
        arms=[(start,arm) for start in GROUPS for arm in ("A1","A2") if arm=="A1" or start not in skipped]
        self.publish("cache_verified",skipped_for_no_signal=skipped,cache_stats={k:meta[k]["stats"] for k in GROUPS})
        config=ROOT/"training_config.json"
        if not config.is_file():
            self.publish("profiling")
            for batch in (4,2,1):
                samples={}
                success=True
                try:
                    for start,arm in arms:
                        model.load_state_dict(cp[start]["model"],strict=True)
                        samples[start+"_"+arm]=self.train(model,training,train,start,arm,hashes,cache,meta,2,batch,
                                                           profiling=True)
                except torch.cuda.OutOfMemoryError:
                    success=False
                if success:
                    break
                release()
            else:
                raise RuntimeError("Profiling exhausted the physical batch sizes")
            each=max(r["seconds_per_step"] for r in samples.values())*math.ceil(len(train)/8)
            available=self.deadline-time.time()-45*60
            choices=[n for n in (6,4,2) if 1.25*each*len(arms)*n<=available]
            if not choices:
                self.publish("budget_insufficient",stage="profiling",seconds_per_arm_epoch=each)
                return
            w.save_json(config,{"epochs":max(choices),"physical_batch":batch,"effective_batch":8,
                              "profile":samples,"estimated_seconds_per_arm_epoch":each,
                              "start_unix":self.state["start_unix"],"train_deadline":self.deadline-45*60})
        settings=read(config)
        self.publish("training_locked",epochs=settings["epochs"],batch=settings["physical_batch"],
                     seconds_per_arm_epoch=settings["estimated_seconds_per_arm_epoch"],arms=arms)

        def receipt(start,arm):
            file=ROOT/"training"/start/arm/"resume.pth"
            return torch.load(file,map_location="cpu",weights_only=True) if file.is_file() else None

        ended=False
        for epoch in range(1,settings["epochs"]+1):
            for start,arm in arms:
                prior=receipt(start,arm)
                if prior is not None and prior["epoch"]>=epoch:
                    del prior
                    continue
                del prior
                if time.time()>=settings["train_deadline"]:
                    ended=True
                    break
                self.publish("training_arm",start=start,arm=arm,epoch=epoch)
                model.load_state_dict(cp[start]["model"],strict=True)
                result=self.train(model,training,train,start,arm,hashes,cache,meta,epoch,
                                  settings["physical_batch"],deadline=settings["train_deadline"])
                if result["status"]!="complete":
                    ended=True
                    break
                print("SELECTIVE_EPOCH",start,arm,epoch,json.dumps(result["history"][-1]),flush=True)
            if ended:
                break

        receipts={(start,arm):receipt(start,arm) for start,arm in arms}
        common=min(r["epoch"] if r else 0 for r in receipts.values())
        if common<2:
            self.publish("budget_insufficient",stage="training",common_epochs=common)
            return
        hist={f"{k[0]}_{k[1]}":r["history"][:common] for k,r in receipts.items()}
        for ix in range(common):
            check(len({h[ix]["plan_sha256"] for h in hist.values()})==1 and
                  all(h[ix]["images"]==1258 and h[ix]["optimizer_steps"]==158 for h in hist.values()),
                  "Paired sequence or update counts differ")
        del receipts
        w.save_json(ROOT/"training_history.json",hist)
        plan={"raw":{"base":"raw_base"},"A0":{"base":"A0_base"}}
        out=ROOT/"checkpoints"
        out.mkdir(exist_ok=True)
        for start,arm in arms:
            self.check_time()
            name=start+("_truth" if arm=="A1" else "_kd")
            model.load_state_dict(cp[start]["model"],strict=True)
            frozen=cp[start]["model"]
            snapshot=ROOT/"training"/start/arm/f"epoch{common}.pth"
            model.heads.detection.load_state_dict(w.load_checkpoint(snapshot),strict=True)
            update={k:t.detach().cpu() for k,t in model.state_dict().items()}
            changed=[k for k,t in update.items() if not torch.equal(t,frozen[k])]
            check(bool(changed) and all(k.startswith("heads.detection.") and k!="heads.detection.scales" for k in changed),
                  "Changed frozen tensors or empty update")
            file=out/(name+".pth")
            atomic_save({"model":update,"args":cfg,"epoch":cp[start]["epoch"],"joint_recipe":w.RULE,
                         "student_epochs":common,"seed":42,"start_sha256":hashes[start],
                         "teacher_sha256":FULL_TEACHER if arm=="A2" else None,
                         "cache_sha256":meta[start]["ledger_sha256"] if arm=="A2" else None,
                         "arm":name,"changed_tensors":changed},file)
            model.load_state_dict(w.load_checkpoint(file)["model"],strict=True)
            del update
            self.publish("replay",start=start,arm=name,epoch=common,checkpoint_sha256=w.sha(file))
            score_one(model,validation,cfg,val,name,ROOT,checkpoint_sha256=w.sha(file))
            plan[start]["truth" if arm=="A1" else "kd"]=name
        finish_scores(ROOT,plan)
        self.publish("complete",common_epochs=common,planned_epochs=settings["epochs"],arm_names=plan)

    def train(self,model,ds,train,start,arm,hashes,cache,meta,epoch,batch,profiling=False,deadline=None):
        directory=ROOT/"training"/start
        def save_epoch(e,m,_):
            target=directory/arm/f"epoch{e}.pth"
            target.parent.mkdir(parents=True,exist_ok=True)
            atomic_save({k:v.detach().cpu() for k,v in m.heads.detection.state_dict().items()},target)
        return run_student(model,ds,train,arm,cache[start] if arm=="A2" else None,directory,
            epochs=epoch,batch_size=batch,source_sha256=hashes[start],
            cache_sha256=meta[start]["ledger_sha256"] if arm=="A2" else None,
            profile_steps=8 if profiling else None,epoch_callback=None if profiling else save_epoch,
            deadline_unix=deadline,targeted_loss=selective_distillation_losses)

    def export(self):
        names=("selective_summary.json","选择性蒸馏配对评测.md","selective_instances.csv",
               "selective_fp.csv","selective_score.log","state.json","training_history.json","training_config.json")
        paths=[ROOT/n for n in names]+[p for p in ROOT.glob("*_cache.json")]
        out=ROOT/"selective_brief.zip"
        with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
            for path in paths:
                if path.is_file():
                    z.write(path,path.name)
        s=base64.b64encode(out.read_bytes()).decode()
        width=4500
        transfer=ROOT/"selective_transfer.txt"
        tmp=transfer.with_suffix(".partial")
        tmp.write_text("\n".join(f"{i//width:04d} {s[i:i+width]}" for i in range(0,len(s),width)))
        tmp.replace(transfer)
        print("SELECTIVE_BRIEF",self.state["status"],out.stat().st_size,w.sha(out),flush=True)


if __name__=="__main__":
    job=Experiment()
    try:
        if job.state.get("status") not in {"complete","budget_insufficient"}:
            job.run()
    except TimeoutError as e:
        job.publish("budget_insufficient",stage=job.state.get("status"),reason=str(e))
    except Exception as e:
        job.publish("error",failed_stage=job.state.get("status"),error=f"{type(e).__name__}: {e}")
        raise
    finally:
        job.export()
