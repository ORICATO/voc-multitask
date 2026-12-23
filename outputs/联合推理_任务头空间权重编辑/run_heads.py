"""Compare independent, training-calibrated task-head edits with fixed joint inference."""
import gzip
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BACK = Path(os.environ.get("WSP_BASE_CODE", HERE.parent / "联合推理_骨干权重编辑"))
sys.path.insert(0, str(BACK))
import run_wsp as w

HEADS = {"cls": "classification", "det": "detection", "seg": "segmentation"}
NAMES = ("baseline", *HEADS, "all_heads")
RULE_DIGEST = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"


def apply_patch(base, patch):
    result = dict(base)
    for key, delta in patch.items():
        old = base[key]
        assert old.is_floating_point() and old.shape == delta.shape
        after = old + delta.detach().to(old)
        assert torch.isfinite(after).all() and not torch.equal(after, old), key
        result[key] = after
    return result


def load_rows(name, condition="clean"):
    path = HERE / "评估" / f"{name}_{condition}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def audit(base, rows):
    assert len(base) == len(rows) == 315
    result = {}
    for k in ("small_cls", "tiny_detect", "crowd_detect"):
        changed = []
        for a, b in zip(base, rows):
            assert a["id"] == b["id"] and a["gt"] == b["gt"] and a["y"] == b["y"]
            assert a[k][1] == b[k][1]
            d = b[k][0] - a[k][0]
            if d:
                changed.append([a["id"], d])
        result[k] = {"gained_net_hits_in_images": sum(max(0,d) for _,d in changed),
                     "lost_net_hits_in_images": sum(max(0,-d) for _,d in changed), "images": changed}
    return result


def fit_heads(cp, model, train, dest):
    cfg, base = cp["args"], cp["model"]
    data = w.VOCMultiTask(w.DATA,train,False,canvas=cfg["canvas"],with_original=True)
    trainable = set(dict(model.named_parameters()))
    combined = {}
    all_changes = {}
    dest.mkdir(exist_ok=True)
    for name in HEADS:
        print("calibrating", name, flush=True)
        patch, stats = importlib.import_module(name+"_edit").build(model,data,train)
        assert patch and not set(combined).intersection(patch)
        assert all(k in trainable and k.startswith("heads."+HEADS[name]+".") for k in patch)
        assert all(torch.equal(x.cpu(),base[k]) for k,x in model.state_dict().items())
        combined.update(patch)
        w.save_json(HERE / "校准" / (name+".json"),stats)
        all_changes[name] = patch
    all_changes["all_heads"] = combined
    meta = {}
    for name, patch in all_changes.items():
        state = apply_patch(base,patch)
        path = dest / (name+".pth")
        part = path.with_suffix(".partial")
        torch.save({"model":state,"args":cfg,"epoch":cp["epoch"],"task_head_edit":name,
                    "joint_recipe":w.RULE,"source_sha256":w.EXPECTED_SHA},part)
        part.replace(path)
        restored = w.load_checkpoint(path)["model"]
        assert restored.keys()==base.keys() and all(torch.equal(x,restored[k]) for k,x in state.items())
        diffs = {k:int(torch.count_nonzero(restored[k]-base[k])) for k in patch}
        assert all(torch.equal(x,base[k]) for k,x in restored.items() if k not in patch)
        meta[name]={"sha256":w.sha(path),"changed":diffs}
        del state, restored
        print("verified checkpoint",name,diffs,flush=True)
    w.save_json(HERE/"weights_verified.json",meta)
    return meta


def completed(name, condition, ids):
    result = HERE / "评估" / f"{name}_{condition}.json"
    ledger = result.with_suffix(".jsonl.gz")
    if not result.is_file() or not ledger.is_file():
        return False
    rec = json.loads(result.read_bytes())
    if rec["n"] != len(ids) or w.sha(ledger) != rec["evidence_sha256"]:
        return False
    return [r["id"] for r in load_rows(name, condition)] == ids


def run():
    w.HERE = HERE
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    assert w.sha(w.SOURCE) == w.EXPECTED_SHA and w.sha(w.RULE_PATH/"overall_rules.py") == RULE_DIGEST
    cp = w.load_checkpoint(w.SOURCE)
    cfg, base = cp["args"], cp["model"]
    train, val = w.split_ids(w.DATA, cfg["seed"], cfg["train_ratio"])
    assert (len(train),len(val)) == (1258,315) and set(train).isdisjoint(val)
    assert val == (next(w.PROJECT.glob("*Cloud Studio*"))/"val_ids.txt").read_text().split()
    model = w.checked_model(base)
    dest = HERE / "权重"
    verified = HERE / "weights_verified.json"
    resumed = verified.exists()
    if resumed:
        meta = json.loads(verified.read_bytes())
        assert set(meta) == set(NAMES[1:])
        assert all(w.sha(dest/(n+".pth"))==meta[n]["sha256"] for n in meta)
    else:
        meta = fit_heads(cp, model, train, dest)
    conditions = ("dark","contrast","blur","noise")
    with torch.inference_mode():
        for name in NAMES:
            model.load_state_dict(base if name=="baseline" else w.load_checkpoint(dest/(name+".pth"))["model"])
            for condition in (("clean",*conditions) if name=="all_heads" else ("clean",)):
                if resumed and completed(name, condition, val):
                    print("verified saved evaluation",name,condition,flush=True)
                    continue
                w.score(name,model,cfg,val,condition)
    base_rows=load_rows("baseline")
    results={}
    paired={}
    for name in NAMES:
        rows=load_rows(name)
        assert [x["id"] for x in rows]==val
        rec=w.summarize(rows)
        saved=json.loads((HERE/"评估"/(name+"_clean.json")).read_bytes())
        assert all(rec[k]==saved[k] for k in rec)
        results[name]=rec
        paired[name]=audit(base_rows,rows)
    environment={"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),"baseline_sha256":w.EXPECTED_SHA}
    previous=json.loads((BACK/"评估/baseline_clean.json").read_bytes())
    assert max(abs(results["baseline"][k]-previous[k]) for k in ("miou","macro_f1","map50"))<0.001
    stress={}
    for condition in conditions:
        ref_path=BACK/"评估"/f"baseline_{condition}.json"
        ref=json.loads(ref_path.read_bytes())
        ledger=ref_path.with_suffix(".jsonl.gz")
        assert w.sha(ledger)==ref["evidence_sha256"]
        other=load_rows("all_heads",condition)
        with gzip.open(ledger,"rt",encoding="utf8") as f:
            reference=[json.loads(line) for line in f]
        assert [x["id"] for x in reference]==val==[x["id"] for x in other]
        assert abs(w.summarize(reference)["mean"]-ref["mean"])<1e-8
        stress[condition]={"baseline":ref["mean"],"all_heads":w.summarize(other)["mean"]}
    w.save_json(HERE/"cloud_head_summary.json",{"cloud":environment,"metrics":results,"stress":stress,
                "paired":paired,"weight_checks":meta,"train_n":len(train),"val_n":len(val)})
    print("HEADS_COMPLETE",flush=True)

if __name__ == "__main__":
    run()
