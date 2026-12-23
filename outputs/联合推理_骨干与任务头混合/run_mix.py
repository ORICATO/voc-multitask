"""Run the full backbone-by-head matrix, verify fixed controls and replay selected models."""
import base64
import copy
import hashlib
import json
import os
import platform
import sys
import zipfile
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent
BACK=Path(os.getenv("WSP_BASE_CODE",HERE.parent/"联合推理_骨干权重编辑"))
HEAD=Path(os.getenv("MIX_HEADS_ROOT",HERE.parent/"联合推理_任务头空间权重编辑"))
sys.path.insert(0,str(BACK))
import run_wsp as w
from assemble_mix import MixAssembler
from score_mix import score_group, iter_rows

BACKS=("baseline","small_thin","crowded","confusion","coverage","imaging","task_preserve")
HEADS=("none","cls","det","seg","cls_det","cls_seg","det_seg","all_heads")
FIELDS=("macro_f1","map50","miou","mean")


def read(path):
    return json.loads(path.read_bytes())


def assert_close(a,b,tol):
    for field in FIELDS:
        if abs(float(a[field])-float(b[field]))>tol:
            raise ValueError((field,a[field],b[field],tol))


def group_score(mix, model, edited, ds, cfg, back, historical, fingerprint):
    tag=back+("_historical" if historical else "_heads")
    folder=HERE/"rows"
    folder.mkdir(exist_ok=True)
    path=folder/(tag+".json")
    ledger=folder/(tag+".jsonl.gz")
    keys=("none",) if historical else HEADS
    if path.is_file() and ledger.is_file():
        previous=read(path)
        if previous["protocol"]==fingerprint and previous["sha256"]==w.sha(ledger):
            print("resumed",tag,flush=True)
            return previous["metrics"]
    mix.load_into(model,back,"historical" if historical else "none")
    scores=score_group(model,None if historical else edited,ds,cfg,condition="clean",batch_size=6,
                       ledger=ledger,qa_images=1,combinations=list(keys))
    assert set(scores)==set(keys)
    for name in keys:
        evidence=list(iter_rows(ledger,name))
        assert [r["id"] for r in evidence] == list(ds.ids)
        check=w.summarize(evidence)
        assert scores[name]["n"]==check["n"]==315
        assert_close(check,scores[name],1e-8)
        assert check["targets"]==scores[name]["targets"], (tag,name)
    result={"historical":scores["none"]} if historical else scores
    w.save_json(path,{"protocol":fingerprint,"sha256":w.sha(ledger),"metrics":result})
    print("scored",tag,{k:round(v["mean"],5) for k,v in result.items()},flush=True)
    return result


def export_and_replay(mix, model, ds, cfg, matrix, group, choice, fingerprint):
    back,head=choice
    dest=HERE/"winners"/group
    dest.mkdir(parents=True,exist_ok=True)
    resultfile=dest/"replay.json"
    if resultfile.exists() and (dest/"winner.pth").exists():
        record=read(resultfile)
        if record["protocol"]==fingerprint and record["checkpoint_sha256"]==w.sha(dest/"winner.pth"):
            return record
    selected=head.split("_") if head in ("cls_det","cls_seg","det_seg") else head
    mix.export_winner(back,selected,dest)
    ck=w.load_checkpoint(dest/"winner.pth")
    model.load_state_dict(ck["model"],strict=True)
    del ck
    w.HERE=dest
    with torch.inference_mode():
        w.score(group,model,cfg,list(ds.ids),"clean")
    result=read(dest/"评估"/(group+"_clean.json"))
    assert_close(result,matrix[back][head],1e-7)
    assert result["targets"]==matrix[back][head]["targets"]
    record={"protocol":fingerprint,"backbone":back,"heads":head,"metrics":result,
            "checkpoint_sha256":w.sha(dest/"winner.pth"),"patch_sha256":w.sha(dest/"winner_patch.pth")}
    w.save_json(resultfile,record)
    return record


def text_packet(source, target, width):
    packet=base64.b64encode(source.read_bytes()).decode("ascii")
    with target.open("w",encoding="ascii") as f:
        for index,start in enumerate(range(0,len(packet),width)):
            f.write(f"{index:04d} {packet[start:start+width]}\n")


def run():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    base_sha=w.sha(w.SOURCE)
    assert base_sha==w.EXPECTED_SHA
    profile={p.name:w.sha(p) for p in (HERE/"score_mix.py",HERE/"assemble_mix.py",HERE/"historical_head.pth",
             BACK/"run_wsp.py", w.RULE_PATH/"overall_rules.py",HEAD/"weights_verified.json",BACK/"verification.json")}
    assert profile["overall_rules.py"]=="3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
    fingerprint=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    mix=MixAssembler(w.SOURCE,BACK,HEAD)
    mix.audit_all()
    cp=w.load_checkpoint(w.SOURCE)
    cfg=cp["args"]
    model=w.checked_model(cp["model"])
    del cp
    edited=copy.deepcopy(model.heads).eval().requires_grad_(False)
    edited.load_state_dict(mix.head_state_dict("all_heads"),strict=True)
    train,val=w.split_ids(w.DATA,cfg["seed"],cfg["train_ratio"])
    assert len(train)==1258 and len(val)==315 and set(train).isdisjoint(val)
    assert val==(next(w.PROJECT.glob("*Cloud Studio*"))/"val_ids.txt").read_text().split()
    ds=w.VOCMultiTask(w.DATA,val,False,canvas=cfg["canvas"],with_original=True)
    env={"cloud_gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),"python":platform.python_version(),
         "n_train":len(train),"n_val":len(val),"baseline_sha256":base_sha,"components":profile}
    w.save_json(HERE/"mix_environment.json",env)
    print("MIX_START",env["cloud_gpu"],"7 x 9, 315 images",flush=True)
    matrix={}
    previous_heads=read(HEAD/"cloud_head_summary.json")["metrics"]
    for back in BACKS:
        scores=group_score(mix,model,edited,ds,cfg,back,False,fingerprint)
        scores.update(group_score(mix,model,edited,ds,cfg,back,True,fingerprint))
        matrix[back]=scores
        reference=read(BACK/"评估"/(back+"_clean.json"))
        assert_close(scores["none"],reference,1e-6)
        assert scores["none"]["targets"]==reference["targets"]
        if back=="baseline":
            for head in ("cls","det","seg","all_heads"):
                assert_close(scores[head],previous_heads[head],1e-6)
                assert scores[head]["targets"]==previous_heads[head]["targets"]
            assert abs(scores["historical"]["mean"]-85.4258)<.001
        w.save_json(HERE/"mix_progress.json",matrix)
    assert sum(map(len,matrix.values()))==63
    w.save_json(HERE/"mix_metrics.json",matrix)
    choices={"local_heads":max(((b,h) for b in BACKS[1:] for h in HEADS[1:]),key=lambda k:matrix[k[0]][k[1]]["mean"]),
             "historical_head":max(((b,"historical") for b in BACKS[1:]),key=lambda k:matrix[k[0]][k[1]]["mean"])}
    checks={tag:export_and_replay(mix,model,ds,cfg,matrix,tag,pair,fingerprint) for tag,pair in choices.items()}
    w.save_json(HERE/"winner_checks.json",checks)
    import report_mix
    report_mix.generate(HERE/"mix_metrics.json",HERE)
    files=[HERE/n for n in ("mix_metrics.json","mix_environment.json","winner_checks.json","mix_ranking.json","骨干与任务头混合实验报告.md")]
    files.extend(sorted((HERE/"winners").glob("*/winner_manifest.json")))
    with zipfile.ZipFile(HERE/"cloud_mix_brief.zip","w",zipfile.ZIP_DEFLATED) as pack:
        for path in files:
            pack.write(path,path.relative_to(HERE).as_posix())
    text_packet(HERE/"cloud_mix_brief.zip",HERE/"brief_transfer.txt",1900)
    with zipfile.ZipFile(HERE/"winner_patches.zip","w",zipfile.ZIP_DEFLATED) as pack:
        for p in sorted((HERE/"winners").glob("*/winner_patch.pth")):
            pack.write(p,p.relative_to(HERE).as_posix())
        pack.write(HERE/"assemble_mix.py","assemble_mix.py")
    text_packet(HERE/"winner_patches.zip",HERE/"patch_transfer.txt",6000)
    print("MIX_COMPLETE",choices,"brief",w.sha(HERE/"cloud_mix_brief.zip"),"patches",w.sha(HERE/"winner_patches.zip"),flush=True)

if __name__=="__main__":
    run()
