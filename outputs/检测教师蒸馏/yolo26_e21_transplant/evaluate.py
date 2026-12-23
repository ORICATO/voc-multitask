"""Evaluate one E21 detector transplant, using the course's locked native and joint scorers."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np
import torch

MODES = ("native", "joint")
METRICS = ("macro_f1", "map50", "miou", "mean")
GROUPS = ("all", "tiny", "small_01_to_05", "under5")
CONTRASTS = (("head","fcos3"), ("neck","head"), ("neck_kd","neck"))
VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
RULE_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
RULE = {"cls":"box_and_mask","det":"box_mask","seg":"image_and_box"}
SPLITS = {
    "c273580005a4bffa3da56da89406546878da514cfeae8452a311d83315940957": ("dev200",(476,50,102,152)),
    "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650": ("val315",(676,53,122,175)),
}
PILOT = Path(os.environ.get("VOC_PILOT",Path(__file__).resolve().parents[1]))
sys.path.append(str(PILOT))
from evidence import match_instances


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _course():
    wsp = Path(os.environ.get("WSP_BASE_CODE", Path(__file__).resolve().parents[2]/"联合推理_骨干权重编辑"))
    if str(wsp) not in sys.path:
        sys.path.append(str(wsp))
    import run_wsp
    _check(run_wsp.RULE == RULE and run_wsp.sha(run_wsp.RULE_PATH/"overall_rules.py") == RULE_SHA,
           "Wrong course joint recipe or source hash")
    return run_wsp


def annotation_groups(area):
    # Match the FP32 comparisons in row_record, including boxes exactly on a boundary.
    if np.float32(area) < np.float32(.01):
        return ("all","tiny","under5")
    if np.float32(area) < np.float32(.05):
        return ("all","small_01_to_05","under5")
    return ("all",)


def instance_evidence(image_id, size, gt, predictions):
    hits = {m:match_instances(predictions[m],gt) for m in MODES}
    boxes = np.asarray(gt["boxes"],dtype=np.float32).reshape(-1,4)
    frac = np.prod(boxes[:,2:]-boxes[:,:2],axis=1) / np.float32(size[0]*size[1])
    rows = []
    for j,(box,c,a) in enumerate(zip(gt["boxes"],gt["labels"],frac,strict=True)):
        r = dict(image_id=image_id,gt_index=j,class_id=int(c),class_name=VOC[c-1],box=box,
                 area_fraction=float(a),groups=list(annotation_groups(float(a))))
        for mode, matched in hits.items():
            idx = matched.get(j)
            r[mode] = dict(hit=idx is not None, pred_index=idx,
                           score=predictions[mode]["scores"][idx] if idx is not None else None)
        rows.append(r)
    fp = {m:sum(s >= .5 for s in predictions[m]["scores"])-len(hits[m]) for m in MODES}
    return rows,fp


def recall_table(instances,mode):
    table = {}
    for group in GROUPS:
        selected = [r for r in instances if group in r["groups"]]
        hits = sum(r[mode]["hit"] for r in selected)
        n = len(selected)
        table[group] = dict(hits=hits,total=n,recall_pct=100*hits/n if n else None)
    return table


def _save_ledger(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=3) as gz:
            for record in records:
                gz.write((json.dumps(record,separators=(",",":"),allow_nan=False)+"\n").encode())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _latency(model,examples,device,w):
    """Fixed batch-one wall time for forward, decoding and joint readout; exclude JPEG, H2D and scoring."""
    frames = [(sample["image"].unsqueeze(0).to(device=device,dtype=torch.float32),[sample["geometry"]]) for sample in examples]
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    def predict(x,g):
        outputs = model(x,g)
        pred, = model.predict(outputs,g)
        return w.apply_selected(pred,outputs["segmentation"][0],g[0],w.RULE)
    for x,g in frames[:2]:
        predict(x,g)
    sync()
    elapsed = []
    for x,g in frames:
        start = time.perf_counter()
        predict(x,g)
        sync()
        elapsed.append(1000*(time.perf_counter()-start))
    return dict(measured=True,batch_size=1,images=len(frames),warmup=2,
                ids=[s["image_id"] for s in examples],median_ms=statistics.median(elapsed),
                mean_ms=statistics.mean(elapsed),p95_ms=float(np.percentile(elapsed,95)),per_image_ms=elapsed,
                device=str(device),scope="FP32 model.forward + model.predict + joint, excludes H2D, I/O and scoring")


@torch.inference_mode()
def score(model, ds, name, *, ledger=None):
    """Evaluate the archived dev200 or val315 once in fixed order; an optional gzip ledger also enables latency timing."""
    w = _course()
    ids = list(ds.ids)
    digest = hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
    _check(digest in SPLITS and len(ids)==len(set(ids)), "Unexpected dataset IDs/order")
    split, denominators = SPLITS[digest]
    _check(ds.canvas==512 and not ds.train and ds.with_original, "Need original-view, 512 course inputs and GT")
    params = list(model.parameters())
    _check(bool(params) and all(p.dtype==torch.float32 for p in params),"Expected FP32 model")
    device = params[0].device
    model.eval()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    native,joint,instances,records,examples = [],[],[],[],[]
    false_positives = dict.fromkeys(MODES,0)
    frozen_outputs = hashlib.sha256()
    with torch.autocast(device_type=device.type,enabled=False):
        for start in range(0,len(ids),6):
            batch = [ds[j] for j in range(start,min(start+6,len(ids)))]
            _check([s["image_id"] for s in batch]==ids[start:start+len(batch)], "Dataset reordered samples")
            geometry = [s["geometry"] for s in batch]
            _check(all(not g.flipped for g in geometry), "Unexpected flipped validation image")
            x = torch.stack([s["image"] for s in batch]).to(device=device,dtype=torch.float32)
            outputs = model(x,geometry)
            predictions = model.predict(outputs,geometry)
            for i,(sample,g,p) in enumerate(zip(batch,geometry,predictions,strict=True)):
                raw = w.row_record(sample,p)
                q = w.apply_selected(p,outputs["segmentation"][i],g,w.RULE)
                _check(torch.equal(p["boxes"],q["boxes"]) and torch.equal(p["labels"],q["labels"]),
                       "Joint scorer lost native box correspondence")
                coupled = w.row_record(sample,q)
                raw_gt = raw["gt"]
                _check(raw_gt==coupled["gt"], "Different native and joint truth")
                size = list(sample["original_size"])
                if split=="val315":
                    frozen_outputs.update(raw["id"].encode()+b"\x00")
                    for field in ("class_probabilities","mask"):
                        frozen_outputs.update(p[field].detach().cpu().contiguous().numpy().tobytes())
                events,fp = instance_evidence(raw["id"],size,raw_gt,{"native":raw["pred"],"joint":coupled["pred"]})
                instances.extend(events)
                native.append(raw)
                joint.append(coupled)
                for m in MODES:
                    false_positives[m] += fp[m]
                if ledger is not None:
                    records.append({**coupled, "size":size,"native_scores":raw["pred"]["scores"],
                                    "native_tasks":{k:raw[k] for k in ("cls","cm","small_cls","tiny_detect","crowd_detect")},
                                    "instances":events, "fixed_threshold_fp":fp})
                    if len(examples)<16:
                        examples.append({"image":sample["image"],"geometry":g,"image_id":sample["image_id"]})
        latency = _latency(model,examples,device,w) if examples else {"measured":False}
    result = dict(name=name,split=split,ids_sha256=digest,images=len(ids),image_forwards=len(ids),eval_batch=6,
                  parameters=sum(p.numel() for p in params),latency=latency,recall={},precision="FP32",rule_sha256=RULE_SHA)
    for m,rows in (("native",native),("joint",joint)):
        summary = w.summarize(rows)
        rec = recall_table(instances,m)
        _check(tuple(rec[g]["total"] for g in GROUPS)==denominators,
               f"Unexpected box-area denominators for {split}")
        _check(summary["targets"]["tiny_detect"]==[rec["tiny"]["hits"],rec["tiny"]["total"]],
               "Independent detector matcher differs from course scorer")
        n = rec["all"]["total"]
        tp = rec["all"]["hits"]
        summary.update(TP=tp,FP=false_positives[m],FN=n-tp)
        result[m]=summary
        result["recall"][m]=rec
    if split=="val315" or ledger is not None:
        result["instances"]=instances
    if split=="val315":
        result["native_class_probs_and_mask_sha256"]=frozen_outputs.hexdigest()
    if ledger is not None:
        result.update(ledger_sha256=_save_ledger(ledger,records),ledger_name=Path(ledger).name)
    return result


def _events(record):
    ev = record["instances"]
    keys = [(r["image_id"],r["gt_index"]) for r in ev]
    _check(len(set(keys))==len(keys), "Duplicate image/GT instance in paired records")
    return ev


def _compare(before, after):
    first,second = _events(before),_events(after)
    updates = {m:{g:{"gained":[],"lost":[]} for g in GROUPS} for m in MODES}
    for a,b in zip(first,second,strict=True):
        key = ("image_id","gt_index","class_id","box","area_fraction","groups")
        _check(all(a[k]==b[k] for k in key), "Paired XML identities, geometry or subset membership differ")
        for m in MODES:
            h0,h1 = a[m]["hit"],b[m]["hit"]
            if h0 != h1:
                event = dict(image_id=a["image_id"],gt_index=a["gt_index"],class_id=a["class_id"],class_name=a["class_name"])
                for g in a["groups"]:
                    updates[m][g]["gained" if h1 else "lost"].append(event)
    out={}
    for m in MODES:
        delta = {k: float(after[m][k] - before[m][k]) for k in METRICS}
        for g,ev in updates[m].items():
            ga,lo = len(ev["gained"]),len(ev["lost"])
            a,b = before["recall"][m][g],after["recall"][m][g]
            _check(a["total"]==b["total"] and ga-lo==b["hits"]-a["hits"], "Paired hits do not reconcile")
            ev.update(gained_count=ga,lost_count=lo,delta_hits=ga-lo,total=a["total"],
                      delta_recall_pp=b["recall_pct"]-a["recall_pct"] if a["total"] else None)
        out[m] = dict(delta_pp=delta, net_fp=after[m]["FP"]-before[m]["FP"], recall=updates[m])
    return out


def paired_report(scores,winner):
    """Report the prelocked winner, three sequential contrasts and independent tiny recall target."""
    _check(set(scores)=={"base","fcos3","head","neck","neck_kd"} and winner in ("head","neck","neck_kd"),
           "Missing arms or invalid preselected winner")
    _check(all(s["split"]=="val315" and s["ids_sha256"] in SPLITS and SPLITS[s["ids_sha256"]][0]=="val315"
               for s in scores.values()), "Final report requires the locked 315-image split")
    _check(len({s["native_class_probs_and_mask_sha256"] for s in scores.values()})==1,
           "Arms differ in native classification probabilities or full native masks")
    contrasts = {f"{a}_vs_{b}":_compare(scores[b],scores[a]) for a,b in CONTRASTS}
    delta = _compare(scores["base"],scores[winner])
    joint = delta["joint"]["delta_pp"]
    checks = {"mean_at_least_plus_0.10pp":joint["mean"] >= .10-1e-10,
              "map50_strict_gain":joint["map50"] > 0,
              "macro_f1_at_least_minus_0.20pp":joint["macro_f1"] >= -.2-1e-10,
              "miou_at_least_minus_0.20pp":joint["miou"] >= -.2-1e-10}
    tiny = scores[winner]["recall"]["joint"]["tiny"]
    _check(tiny["total"]==53,"Incorrect tiny-target denominator")
    kd = contrasts["neck_kd_vs_neck"]["joint"]["delta_pp"]
    return dict(winner=winner,images=315,identical_native_class_probs_and_masks=True,
                contrasts=contrasts,winner_vs_base=delta,
                acceptance=dict(passed=all(checks.values()),checks=checks,reference="base",mode="joint"),
                tiny_goal=dict(passed=tiny["hits"]>=14,hits=tiny["hits"],total=tiny["total"],minimum=14),
                distillation=dict(reference="neck",candidate="neck_kd",joint_delta_pp=kd,
                                  mean_direction="up" if kd["mean"]>0 else "down" if kd["mean"]<0 else "unchanged",
                                  map50_direction="up" if kd["map50"]>0 else "down" if kd["map50"]<0 else "unchanged"))
