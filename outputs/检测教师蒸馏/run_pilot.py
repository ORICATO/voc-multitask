"""Run the controlled FCOS teacher pilot and publish a small audit archive."""
import argparse
import base64
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import torch

HERE = Path(__file__).resolve().parent
BACK = Path(os.environ["WSP_BASE_CODE"])
sys.path.insert(0,str(BACK))
import run_wsp as w
from pilot_data import prepare, digest_ids

WINNER = "c5f25c3175b0d5e323ee7d564cd6fac5300ffb5f651dbd4004557fa1e8e857a0"
PRETRAIN = "3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81"
RULES = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"


def read(path):
    return json.loads(path.read_bytes())


def load_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def atomic_save(payload,path):
    temporary=path.with_suffix(".partial")
    torch.save(payload,temporary)
    temporary.replace(path)


def check_file(path,digest):
    if not path.is_file() or w.sha(path)!=digest:
        raise ValueError(f"Incorrect source artifact: {path}")


class Pilot:
    def __init__(self,args):
        self.args=args
        self.root=HERE/"run"
        self.root.mkdir(exist_ok=True)
        self.code=w.PROJECT/"基线（不包括权重）"/"_train"
        self.teacher=self.root/"teacher"
        self.teacher.mkdir(exist_ok=True)
        self.state_path=self.root/"state.json"
        self.state=read(self.state_path) if self.state_path.is_file() else {}
        self.state.setdefault("start_unix",time.time())
        self.state.setdefault("budget_seconds",args.minutes*60)
        self.deadline=self.state["start_unix"]+self.state["budget_seconds"]

    def publish(self,status,**fields):
        self.state.update(status=status,updated_unix=time.time(),**fields)
        w.save_json(self.state_path,self.state)
        print("PILOT",status,json.dumps(fields,default=str,ensure_ascii=False),flush=True)

    def require_time(self,seconds=0):
        if time.time()+seconds>self.deadline:
            raise TimeoutError("The fixed T4 time budget is exhausted")

    def teacher_command(self,action,batch,epochs,limit):
        argv=[sys.executable,"-u",str(HERE/"teacher.py"),action,
              "--code",str(self.code),"--data",str(w.DATA),"--pretrained",str(self.args.pretrained),
              "--out",str(self.teacher),"--epochs",str(epochs),"--batch",str(batch),
              "--val-batch","4","--workers","2","--accum",str(4//batch),
              "--split",str(self.root/"split.json"),"--deadline",str(limit)]
        return subprocess.run(argv,timeout=max(1,limit-time.time()+10),check=False).returncode

    def evaluate(self,model,ds,cfg,ids,tag):
        from evidence import evaluate_joint
        ledger=self.root/(tag+".jsonl.gz")
        summary=self.root/(tag+".json")
        if ledger.is_file() and summary.is_file():
            saved=read(summary)
            rows=load_rows(ledger)
            if [x["id"] for x in rows]==ids and saved["ledger_sha256"]==w.sha(ledger):
                return rows,saved["metrics"]
        rows,metrics=evaluate_joint(model,ds,cfg,ids,ledger=ledger,batch_size=6)
        w.save_json(summary,{"metrics":metrics,"ledger_sha256":w.sha(ledger)})
        return rows,metrics

    def run(self):
        from evidence import cache_teacher, teacher_gate, final_comparison, write_final_report
        from teacher import Teacher
        from student import run_student
        if not torch.cuda.is_available():
            raise RuntimeError("The experiment needs a CUDA GPU")
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.publish("checking_input",gpu=torch.cuda.get_device_name(),
                     torch=str(torch.__version__),baseline_sha256=WINNER,teacher_pretrain_sha256=PRETRAIN)
        check_file(self.args.winner,WINNER)
        check_file(self.args.pretrained,PRETRAIN)
        check_file(w.RULE_PATH/"overall_rules.py",RULES)
        checkpoint=w.load_checkpoint(self.args.winner)
        cfg=checkpoint["args"]
        assert cfg["canvas"]==512 and checkpoint["joint_recipe"]==w.RULE
        split=prepare(cfg,self.root/"split.json")
        ids=split["train"]
        dev=split["teacher_dev"]
        val=split["validation"]
        dataset=lambda order, canvas=512: w.VOCMultiTask(w.DATA,order,False,canvas=canvas,with_original=True)
        official_ds=dataset(val)
        self.publish("evaluating_A0",validation_id_sha256=digest_ids(val),strata=split["strata"])
        a0=w.checked_model(checkpoint["model"])
        official0,metrics0=self.evaluate(a0,official_ds,cfg,val,"A0")
        for key,expected in {"map50":80.32482608061548,"miou":83.49563280734003,
                             "macro_f1":92.62928956616857,"mean":85.48324948470803}.items():
            if abs(metrics0[key]-expected)>.001:
                raise ValueError(f"A0 could not reproduce {key}: {metrics0[key]}")
        assert metrics0["targets"]["tiny_detect"]==[12,53] and metrics0["targets"]["crowd_detect"]==[79,164]
        self.publish("A0_verified",A0=metrics0)
        a0_dev,_=self.evaluate(a0,dataset(dev),cfg,dev,"A0_teacher_dev")
        del a0
        gc.collect()
        torch.cuda.empty_cache()

        teacher_config=self.root/"teacher_config.json"
        if not teacher_config.is_file():
            for batch in (4,2,1):
                code=self.teacher_command("profile",batch,8,min(self.deadline,time.time()+900))
                if code==0:
                    break
                if code!=42:
                    raise RuntimeError(f"Teacher profile failed with exit code {code}")
            else:
                raise RuntimeError("Teacher OOM at all physical batch sizes")
            profile=read(self.teacher/"profile.json")
            train_s=profile["estimated_train_epoch_seconds"]
            eval_s=profile["estimated_dev_eval_seconds"]
            limit=min(150*60,self.deadline-time.time()-120*60-20*60-35*60)
            choices=[n for n in (8,12,16,20) if 1.15*(n*train_s+n//2*eval_s)<=limit]
            if not choices:
                return self.publish("budget_insufficient",stage="teacher",profile=profile,teacher_seconds_available=max(0,limit))
            tc={"batch":batch,"epochs":max(choices),"selected_unix":time.time(),"planned_seconds":limit,"profile":profile}
            w.save_json(teacher_config,tc)
        tc=read(teacher_config)
        self.publish("training_teacher",teacher=tc)
        best=self.teacher/"best.pth"
        history=self.teacher/"history.json"
        trained=history.is_file() and best.is_file() and len(read(history))>=tc["epochs"]
        if not trained:
            teacher_until=min(self.deadline-175*60,time.time()+tc["planned_seconds"])
            if teacher_until<=time.time():
                return self.publish("budget_insufficient",stage="teacher_resume")
            code=self.teacher_command("train",tc["batch"],tc["epochs"],teacher_until)
            if code!=0 or not best.is_file():
                if code==75 or time.time()>=teacher_until-15:
                    return self.publish("budget_insufficient",stage="teacher",teacher_exit_code=code)
                raise RuntimeError(f"Teacher training failed with exit code {code}")
        self.require_time()
        self.publish("teacher_qualification")
        teacher=Teacher(pretrained=None).cuda().eval().requires_grad_(False)
        teacher.load_state_dict(w.load_checkpoint(best)["model"],strict=True)
        cache_dev=cache_teacher(teacher,dataset(dev,640),dev,path=self.root/"teacher_dev.jsonl.gz",batch_size=4,
                     student_boundaries=w.MultiTaskHeads().detection.boundaries)
        gate=teacher_gate(cache_dev,a0_dev,dev)
        w.save_json(self.root/"teacher_gate.json",gate)
        self.publish("teacher_qualification_measured",teacher_gate=gate)
        if not gate["passed"]:
            return self.publish("teacher_gate_not_met")

        self.require_time(35*60)
        cachefile=self.root/"teacher_train.jsonl.gz"
        self.publish("exporting_training_cache")
        cache=cache_teacher(teacher,dataset(ids,640),ids,path=cachefile,batch_size=4,
                            student_boundaries=w.MultiTaskHeads().detection.boundaries)
        assert list(cache)==ids and cachefile.is_file()
        cache_sha=w.sha(cachefile)
        del teacher,cache_dev
        gc.collect()
        torch.cuda.empty_cache()
        training_ds=dataset(ids)
        model=w.checked_model(checkpoint["model"])
        self.publish("profiling_student")
        student_cfg=self.root/"student_config.json"
        if not student_cfg.is_file():
            for batch in (4,2,1):
                try:
                    profiles=[run_student(model,training_ds,ids,arm,cache if arm=="A2" else None,self.root,
                                 epochs=2,batch_size=batch,source_sha256=WINNER,
                                 cache_sha256=cache_sha if arm=="A2" else None,profile_steps=8)
                              for arm in ("A1","A2")]
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            else:
                raise RuntimeError("Student OOM at all physical batch sizes")
            per_epoch=math.ceil(len(ids)/8)*sum(x["seconds_per_step"] for x in profiles)
            limit=min(120*60,self.deadline-time.time()-35*60)
            choices=[n for n in (2,4,6) if 1.18*n*per_epoch<=limit]
            if not choices:
                return self.publish("budget_insufficient",stage="paired_students",student_profiles=profiles)
            w.save_json(student_cfg,{"batch":batch,"epochs":max(choices),"profiles":profiles,
                                    "deadline":min(self.deadline-35*60,time.time()+120*60)})
        sc=read(student_cfg)
        self.publish("paired_students_configured",students=sc)
        runs={}
        for arm in ("A1","A2"):
            self.publish("training_"+arm)
            model.load_state_dict(checkpoint["model"],strict=True)
            r=run_student(model,training_ds,ids,arm,cache if arm=="A2" else None,self.root,
                          epochs=sc["epochs"],batch_size=sc["batch"],source_sha256=WINNER,
                          cache_sha256=cache_sha if arm=="A2" else None,deadline_unix=sc["deadline"])
            if r["status"]!="complete":
                return self.publish("budget_insufficient",stage=arm,student_status=r["status"],
                                    completed_epochs=r["completed_epochs"])
            model=r["model"]
            state={name:p.detach().cpu() for name,p in model.state_dict().items()}
            differences={name for name,p in state.items() if not torch.equal(p,checkpoint["model"][name])}
            assert differences and all(name.startswith("heads.detection.") and name!="heads.detection.scales" for name in differences)
            target=self.root/(arm+".pth")
            atomic_save({"model":state,"args":cfg,"epoch":checkpoint["epoch"],
                         "student_arm":arm,"student_epochs":r["completed_epochs"],"source_sha256":WINNER,
                         "teacher_sha256":w.sha(best) if arm=="A2" else None,"joint_recipe":w.RULE},target)
            model.load_state_dict(w.load_checkpoint(target)["model"],strict=True)
            runs[arm]={"checkpoint_sha256":w.sha(target),"changed_parameters":sorted(differences),
                       "optimizer_steps":r["optimizer_steps"],"completed_epochs":r["completed_epochs"]}
            del state
        assert runs["A1"]["optimizer_steps"]==runs["A2"]["optimizer_steps"]
        self.publish("paired_students_evaluating",student_runs=runs)
        records={"A0":official0}
        for arm in ("A1","A2"):
            self.require_time()
            model.load_state_dict(w.load_checkpoint(self.root/(arm+".pth"))["model"],strict=True)
            records[arm],_=self.evaluate(model,official_ds,cfg,val,arm)
        comparison=final_comparison(records)
        w.save_json(self.root/"comparison.json",comparison)
        write_final_report(comparison,self.root/"学生配对结果.md")
        self.publish("complete",teacher_sha256=w.sha(best),train_cache_sha256=cache_sha)

    def export(self):
        paths=[*self.root.glob("*.json"),*self.root.glob("*.md"),*self.teacher.glob("*.json")]
        path=self.root/"pilot_brief.zip"
        with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
            for p in sorted(paths):
                z.write(p,p.relative_to(self.root).as_posix())
        packet=base64.b64encode(path.read_bytes()).decode()
        (self.root/"transfer.txt").write_text("\n".join(f"{i//3000:04d} {packet[i:i+3000]}" for i in range(0,len(packet),3000)))
        print("PILOT_BRIEF",self.state.get("status"),path.stat().st_size,w.sha(path),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winner",type=Path,required=True)
    parser.add_argument("--pretrained",type=Path,required=True)
    parser.add_argument("--minutes",type=int,default=360,choices=range(1,361),metavar="1–360")
    p=Pilot(parser.parse_args())
    try:
        if p.state.get("status") not in {"complete","teacher_gate_not_met","budget_insufficient"}:
            p.run()
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        p.publish("budget_insufficient",reason=str(exc),stage=p.state.get("status"))
    except Exception as exc:
        p.publish("error",failed_stage=p.state.get("status"),error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        p.export()
