"""Original-image VOC pottedplant experiment. Seal all choices before holdout inference."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

import control
import diagnose
import evaluation
import llm_editor
from checkpoint_io import make_layout


BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
CACHE_SHA = "25b1786e231eedd1c951951199222c6e9b8f2e3635294f48593aef1a64b32989"
STAGES = {"C5": "backbone.stages.3.blocks.2.mlp.fc2.weight",
          "C4": "backbone.stages.2.blocks.26.mlp.fc2.weight"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seal(path, obj):
    if path.exists() and read(path) != obj:
        raise RuntimeError(f"Sealed inputs differ: {path}")
    if not path.exists():
        save(path, obj)


def make_split(cache_path, train, val):
    a = np.load(cache_path, allow_pickle=False)
    assert a["ids"].tolist() == train + val and a["names"][15] == "pottedplant"
    ids, labels, logits, sizes = a["ids"], a["labels"][:, 15], a["logits"][:, 15], a["small"]
    groups = {}
    for iid, y, z, s in zip(ids[a["is_val"]], labels[a["is_val"]], logits[a["is_val"]], sizes[a["is_val"]]):
        groups.setdefault((int(y), bool(z >= 0), bool(s)), []).append(str(iid))
    # 142 TN + 2 FP + 6 regular TP + 1 regular FN + 6 small FN = 157.
    quotas = {(-1,False,False):142, (-1,True,False):2,
              (1,True,False):6, (1,False,False):1, (1,False,True):6}
    rng = random.Random(42)
    dev = []
    for group in sorted(groups):
        members = sorted(groups[group])
        rng.shuffle(members)
        dev.extend(members[:quotas.get(group, 0)])
    chosen = set(dev)
    dev, hold = [x for x in val if x in chosen], [x for x in val if x not in chosen]
    assert len(dev) == 157 and len(hold) == 158 and not set(dev).intersection(hold)
    positive = [str(x) for x,y in zip(ids[:len(train)],labels[:len(train)]) if y == 1]
    negative = sorted([(float(z),str(x)) for x,y,z in zip(ids[:len(train)],labels[:len(train)],logits[:len(train)]) if y == -1],
                      key=lambda pair: (-pair[0],pair[1]))
    assert len(positive) == 55
    return {"seed":42, "dev":dev, "hold":hold, "train_calibration":positive+[x for _,x in negative[:64]]}


def tally(rows, base_rows, threshold, detection):
    score = evaluation.metrics(rows, threshold=threshold, detection=detection)
    transitions = {"fixed_fn":[], "new_fp":[], "lost_tp":[], "fixed_fp":[]}
    for row, original, new in zip(rows,base_rows,score["decisions"]):
        assert row["id"] == original["id"] and row["label"] == original["label"]
        old = evaluation.apply_rule(original)
        if row["label"] == 0 or old == new:
            continue
        if row["label"] == 1:
            key = "fixed_fn" if new else "lost_tp"
        else:
            key = "new_fp" if new else "fixed_fp"
        transitions[key].append(row["id"])
    return score,transitions


def relative_size_rule(family, threshold, det):
    if family == "threshold":
        return abs(.5-threshold)
    return 1-det if family == "fusion" else 0


def model_digest(model, skip=None):
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        if key == skip:
            continue
        t = tensor.detach().cpu().contiguous()
        h.update(str((key,str(t.dtype),tuple(t.shape))).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def run(args):
    sys.path[:0] = [str(args.code), str(args.code / "vendor")]
    from backbone import build_backbone
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads
    from data import split_ids
    assert sha(args.weights) == BASE_SHA and sha(args.cache) == CACHE_SHA
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    base = torch.load(args.weights, map_location="cpu", weights_only=True)
    assert base["epoch"] == 20
    cfg = base["args"]
    model.load_state_dict(base["model"], strict=True)
    model = model.float().to(args.device).eval().requires_grad_(False)
    train,val = split_ids(args.data,cfg["seed"],cfg["train_ratio"])
    out = args.out
    split = make_split(args.cache,train,val)
    seal(out / "split.json",split)
    source = Path(__file__).parent
    inputs = {n:sha(source / n) for n in ("experiment.py","diagnose.py","evaluation.py","llm_editor.py","control.py")}
    seal(out/"protocol.json", {"inputs":inputs,"baseline_sha256":BASE_SHA,"cache_sha256":CACHE_SHA,
         "split_sha256":sha(out/"split.json"),"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
         "precision":"FP32","original_forward":True,"batch":8})
    def measure(split_name, ids, name):
        p = out / (split_name+"_"+name+".json")
        t = out / (split_name+"_"+name+"_tasks.json")
        if p.exists() and t.exists():
            return read(p),read(t)
        print("EVALUATE",split_name,name,len(ids),flush=True)
        rows, totals = evaluation.evaluate(model,cfg,args.data,ids,args.device)
        save(p,rows); save(t,totals)
        return rows,totals
    dev,hold = split["dev"],split["hold"]
    base_rows, base_tasks = measure("dev",dev,"baseline")
    assert evaluation.metrics(base_rows)["fn"] == 7
    print("DIAGNOSIS", flush=True)
    (out/"diagnostic").mkdir(exist_ok=True)
    dp=out/"diagnostic/diagnosis.json"
    info=read(dp) if dp.exists() else diagnose.diagnose(model,cfg,args.data,dev,out/"diagnostic",args.device)
    stage=info["stage"]
    print("DIAGNOSED STAGE",stage,flush=True)
    key=STAGES.get(stage)
    protected=model_digest(model,key)
    lockpath=out/"selection.json"
    if not lockpath.exists():
        choices = {}
        all_results = {}
        def candidate(family,name,rows,threshold=.5,det=None,magnitude=0.):
            plant,chg=tally(rows,base_rows,threshold,det)
            plant.pop("decisions")
            return {"family":family,"name":name,"threshold":threshold,"detection":det,
                    "rank":[plant["f1"],plant["small_recall"],-len(chg["new_fp"]),-magnitude],
                    "development":plant,"changes":chg}
        choices["baseline"]=candidate("baseline","original",base_rows)
        for family, grid in (("threshold",(.1,.2,.3,.4)),("fusion",(.35,.50,.70,.85))):
            candidates=[]
            for value in grid:
                th,det=(value,None) if family=="threshold" else (.5,value)
                candidates.append(candidate(family,f"{family}_{value:g}",base_rows,th,det,relative_size_rule(family,th,det)))
            all_results[family]=candidates
            choices[family]=max(candidates,key=lambda x:x["rank"])
        if key:
            stats=diagnose.training_stats(model,cfg,args.data,split["train_calibration"],stage,args.device)
            ref=base["model"][key].detach()
            parameter=dict(model.named_parameters())[key]
            for family,program in (("fixed",control),("llm",llm_editor)):
                parameter.data.copy_(ref)
                proposals=program.propose(model,stage,stats)
                assert len(proposals)==4 and model_digest(model,key)==protected and torch.equal(parameter.detach().cpu(),ref)
                candidates=[]
                for name, patch in proposals.items():
                    assert set(patch)=={key}
                    new=patch[key].detach().cpu()
                    assert new.shape==ref.shape and new.dtype==ref.dtype and torch.isfinite(new).all()
                    cols=torch.where((new!=ref).any(dim=0))[0]
                    assert 0<len(cols)<=8
                    parameter.data.copy_(new)
                    rows,_=measure("dev",dev,name)
                    item=candidate(family,name,rows,magnitude=float((new[:,cols]-ref[:,cols]).norm()))
                    item["columns"]=cols.tolist()
                    candidates.append(item)
                best=max(candidates,key=lambda x:x["rank"])
                cols=torch.tensor(best["columns"])
                patch_name=family+"_columns.pt"
                torch.save({"key":key,"columns":cols,"values":proposals[best["name"]][key][:,cols].contiguous()},out/patch_name)
                best.update(patch=patch_name,patch_sha256=sha(out/patch_name))
                choices[family]=best; all_results[family]=candidates
            parameter.data.copy_(ref)
        assert model_digest(model,key)==protected
        # Family comparisons use comparable decision outcomes; tied families prefer simpler inference.
        family_order=["baseline","threshold","fusion","fixed","llm"]
        eligible=[f for f in family_order if f in choices and (f=="baseline" or
                  choices[f]["development"]["f1"]>choices["baseline"]["development"]["f1"])]
        adopt=max(eligible,key=lambda f:choices[f]["rank"][:3])
        seal(lockpath, {"stage":stage,"choices":choices,"candidates":all_results,"adopt":adopt,
                       "protected_sha256":protected,"protocol_sha256":sha(out/"protocol.json")})
    lock=read(lockpath)
    assert lock["stage"]==stage and lock["protected_sha256"]==protected and lock["protocol_sha256"]==sha(out/"protocol.json")
    print("SEALED",lock["adopt"],sha(lockpath),flush=True)
    base_hold,base_tasks=measure("hold",hold,"baseline")
    bm=evaluation.metrics(base_hold)
    assert (bm["tp"],bm["fn"],bm["fp"],bm["small_n"],bm["ignored"])==(7,6,2,6,1)
    final={}; checkpoints={}
    for family,item in lock["choices"].items():
        if family in ("fixed","llm"):
            assert sha(out/item["patch"])==item["patch_sha256"]
            tile=torch.load(out/item["patch"],weights_only=True,map_location="cpu")
            assert tile["key"]==key
            full=base["model"][key].clone()
            full[:,tile["columns"]]=tile["values"]
            state=dict(base["model"]); state[key]=full
            file=out/(family+"_edited.pt")
            if not file.exists():
                torch.save({"model":state,"args":cfg,"source_epoch":21,"candidate":item["name"],
                            "source_sha256":BASE_SHA},file)
            saved=torch.load(file,map_location="cpu",weights_only=True)
            model.load_state_dict(saved["model"],strict=True)
            assert model_digest(model,key)==protected and torch.equal(model.state_dict()[key].cpu(),full)
            rows,tasks=measure("hold",hold,family)
            layout=out/(family+"_transfer.cpd")
            make_layout(args.weights,file,layout)
            checkpoints[family]={"file":file.name,"sha256":sha(file),"layout":layout.name,"state_frozen":True}
            del saved,state
        else:
            rows,tasks=base_hold,base_tasks
            if family!="baseline": save(out/("hold_"+family+".json"),rows)
        plant,changes=tally(rows,base_hold,item["threshold"],item["detection"])
        displayed={"f1":plant["macro_f1"],"mAP50":tasks["mAP50"],"mIoU":tasks["mIoU"]}
        displayed["mean"]=sum(displayed.values())/3
        final[family]={"name":item["name"],"threshold":item["threshold"],"detection":item["detection"],
                       "plant":plant,"tasks":displayed,"changes":changes}
    save(out/"final.json",{"methods":final,"stage":stage,"adopt":lock["adopt"],"checkpoints":checkpoints,
                          "selection_sha256":sha(lockpath),"n":len(hold),"protected_sha256":protected})
    print("HOLDOUT_VERIFIED",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for opt in ("code","weights","cache","data","out"):
        p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    run(p.parse_args())
