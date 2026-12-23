"""Original VOC images. Fit edits on training only; freeze choice before confirmation."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
DATA = Path(os.environ.get("VOC_RUN_DATA", "/workspace/test_3/VOCdataset"))
PREV = ROOT / "clean_plant3_20261205"
sys.path.extend([str(PREV), str(ROOT / "_train"), str(ROOT / "_train/vendor"), str(ROOT / "baseline_deps")])
from backbone import build_backbone
from data import split_ids
from model import MultiTaskModel
from voc_heads import MultiTaskHeads
from experiment import BASE_SHA, sha, save, read
from checkpoint_io import make_layout
import evaluation
import diagnostic4
import editor4

OUT = HERE / "output"
CLS = "heads.classification.classifier."
C4 = "backbone.stages.2.blocks.26.mlp.fc2.weight"


def now():
    return datetime.now(timezone.utc).isoformat()


def measure(model, cfg, ids, tag):
    rows, tasks = evaluation.evaluate(model, cfg, DATA, ids, "cuda")
    plant = evaluation.metrics(rows, threshold=.5, detection=.5)
    tasks = {k: tasks[k] for k in ("mAP50", "mIoU")}
    tasks["macro_f1"] = plant["macro_f1"]
    tasks["mean"] = sum(tasks.values()) / 3
    for r, decision in zip(rows, plant.pop("decisions")):
        r["decision"] = decision
    save(OUT / (tag + "_rows.json"), rows)
    print("SCORED", tag, "n", len(rows), "small", plant["small_tp"], "fp", plant["fp"], "f1", plant["f1"], flush=True)
    return rows, {"plant": plant, "tasks": tasks}


def verify_patch(source, patch, route):
    allowed = {CLS+"weight", CLS+"bias"} if route == "pool" else {C4}
    assert patch and set(patch) <= allowed
    size = 0.
    changed = {}
    for key, new in patch.items():
        old = source[key]
        assert new.shape == old.shape and new.dtype == old.dtype and new.device.type == "cpu"
        assert bool(torch.isfinite(new).all())
        diff = new != old
        if route == "pool":
            assert not diff[:15].any() and not diff[16:].any()
        else:
            assert int(diff.any(0).sum()) <= 8
        changed[key] = int(diff.sum())
        size += float((new.double()-old.double()).square().sum())
    assert sum(changed.values()) > 0
    return size ** .5, changed


def copy_patch(model, state):
    params = dict(model.named_parameters())
    for k, v in state.items():
        params[k].copy_(v)


def compare(rows, ref):
    assert [(x["id"],x["label"],x["small"]) for x in rows] == [(x["id"],x["label"],x["small"]) for x in ref]
    changed = {k: [] for k in ("new_fp","removed_fp","gained_tp","lost_tp","gained_small","lost_small")}
    for x,b in zip(rows,ref):
        y = x["label"]
        if y == 0 or x["decision"] == b["decision"]:
            continue
        if y == -1:
            key = "new_fp" if x["decision"] else "removed_fp"
        else:
            key = "gained_tp" if x["decision"] else "lost_tp"
            if x["small"]:
                changed["gained_small" if x["decision"] else "lost_small"].append(x["id"])
        changed[key].append(x["id"])
    return changed


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    started = now()
    weights = ROOT / "best_epoch21_model.pth"
    split_file = PREV / "results/split.json"
    assert sha(weights) == BASE_SHA and sha(split_file) == "59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a"
    split = read(split_file)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    base = torch.load(weights, map_location="cpu", weights_only=True)
    cfg, state = base["args"], base["model"]
    assert base["epoch"] == 20 and cfg["class_threshold"] == .5
    train, val = split_ids(DATA, cfg["seed"], cfg["train_ratio"])
    dev, hold, calibration = split["dev"], split["hold"], split["train_calibration"]
    assert len(set(train)) == 1258 and len(dev)==157 and len(hold)==158 and set(dev).isdisjoint(hold)
    assert set(val)==set(dev+hold) and set(train).isdisjoint(val) and set(calibration)<=set(train)
    protocol = dict(started=started, baseline_sha256=BASE_SHA, split_sha256=sha(split_file),
                    source={n:sha(HERE/n) for n in ("run4.py","editor4.py","diagnostic4.py")},
                    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),precision="FP32",
                    objective="FP <= reference FP and small TP > reference small TP, on development",
                    tie_break=["more small TP","fewer FP","more total TP","smaller edit norm","name"],
                    thresholds={"classification":.5,"detection":.5}, train_ids=train, dev_ids=dev,
                    hold_ids=hold, diagnostic_calibration_ids=calibration)
    save(OUT/"protocol.json",protocol)
    model = MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(state,strict=True)
    model = model.float().cuda().eval().requires_grad_(False)
    baseline, ref = measure(model,cfg,dev,"dev_baseline")
    assert (ref["plant"]["small_tp"],ref["plant"]["fp"],ref["plant"]["small_n"]) == (2,4,6)
    diag = diagnostic4.analyze(model,cfg,DATA,calibration,baseline,"cuda")
    route = diag["route"]
    assert route in ("pool","backbone")
    save(OUT/"diagnosis.json",diag)
    print("DIAGNOSIS_ROUTE",route,flush=True)
    proposals = editor4.propose(model,cfg,DATA,train,route,"cuda")
    assert 0<len(proposals)<=12 and len({name for name,_ in proposals})==len(proposals)
    assert all(torch.equal(value.cpu(),state[k]) for k,value in model.state_dict().items())
    assessments = []
    for index,(name,patch) in enumerate(proposals):
        size,changes = verify_patch(state,patch,route)
        copy_patch(model,patch)
        tag = f"dev_edit_{index:02d}"
        rows, item = measure(model,cfg,dev,tag)
        item.update(name=name,index=index,norm=size,parameters=changes,relative=compare(rows,baseline),tag=tag)
        item["eligible"] = item["plant"]["fp"] <= ref["plant"]["fp"] and item["plant"]["small_tp"] > ref["plant"]["small_tp"]
        # Preserve the exact evaluated edit even if the development gate rejects it.
        sparse = {}
        for key,new in patch.items():
            idx = (new.flatten()!=state[key].flatten()).nonzero().flatten()
            sparse[key] = {"indices":idx, "values":new.flatten()[idx].contiguous(), "shape":tuple(new.shape)}
        edits = OUT/"candidate_patches"
        edits.mkdir(exist_ok=True)
        patch_path = edits/(tag+".pt")
        torch.save({"candidate":name,"source_sha256":BASE_SHA,"parameters":sparse},patch_path)
        item["patch_sha256"] = sha(patch_path)
        assessments.append(item)
        copy_patch(model,{k:state[k] for k in patch})
    eligible = [a for a in assessments if a["eligible"]]
    best = min(eligible,key=lambda a:(-a["plant"]["small_tp"],a["plant"]["fp"],-a["plant"]["tp"],a["norm"],a["name"])) if eligible else None
    decision = dict(route=route,baseline=ref,candidates=assessments, selected=best["name"] if best else "baseline",sealed_utc=now())
    save(OUT/"selection.json",decision)
    print("SEALED",decision["selected"],sha(OUT/"selection.json"),flush=True)
    final = dict(selection_sha256=sha(OUT/"selection.json"), dev_success=bool(best), checkpoint=None, hold=None)
    if best:
        name, patch = proposals[best["index"]]
        file = OUT/"round4_edited.pt"
        torch.save({"model":{**state,**patch},"args":cfg,"candidate":name,"source_epoch":21,"source_sha256":BASE_SHA},file)
        layout=OUT/"selected_transfer.cpd"
        make_layout(weights,file,layout)
        final["checkpoint"]={"name":file.name,"sha256":sha(file),"layout":layout.name}
        base_hold,holdref=measure(model,cfg,hold,"hold_baseline")
        restored=torch.load(file,map_location="cpu",weights_only=True)
        model.load_state_dict(restored["model"],strict=True)
        rows,test=measure(model,cfg,hold,"hold_selected")
        final["hold"]={"baseline":holdref,"selected":test,"relative":compare(rows,base_hold)}
    final["finished"]=now()
    save(OUT/"final.json",final)
    print("ROUND4_DONE",final["dev_success"],final["finished"],flush=True)


if __name__=="__main__":
    main()
