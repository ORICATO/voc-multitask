"""Reconcile native A0, frozen joint A0 and selected native teacher on the same 200 dev images."""
import argparse
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
DEFAULT_WINNER = Path("/workspace/voc_epoch21_verify_20261204/wsp_mix_20261206_v1/winners/historical_head/winner.pth")


def json_rows(path, ids):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        rows=[json.loads(line) for line in f]
    if [r["id"] for r in rows]!=ids or len(ids)!=len(set(ids)):
        raise ValueError(f"{path.name}: unexpected image order or duplicate IDs")
    return {r["id"]:r for r in rows}


def same_gt(left,right):
    return (left["labels"]==right["labels"] and
            np.allclose(np.array(left["boxes"]).reshape(-1,4),np.array(right["boxes"]).reshape(-1,4),
                        atol=.001,rtol=0))


@torch.inference_mode()
def native_predictions(w, model, cfg, ds, joint):
    result={}
    device=next(model.parameters()).device
    for start in range(0,len(ds),6):
        samples=[ds[j] for j in range(start,min(start+6,len(ds)))]
        geos=[s["geometry"] for s in samples]
        x=torch.stack([s["image"] for s in samples]).to(device)
        head=model.heads.detection
        out=head(model.backbone(x))
        pred=head.predict(out,geos,score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        for sample,p in zip(samples,pred):
            iid=sample["image_id"]; j=joint[iid]
            gt={k:sample["original_"+k].tolist() for k in ("boxes","labels")}
            if not same_gt(gt,j["gt"]):
                raise ValueError(f"{iid}: A0 validation annotations differ")
            px={k:p[k].cpu().tolist() for k in ("boxes","labels","scores")}
            if (not same_gt(px,j["pred"]) or
                    np.any(np.asarray(j["pred"]["scores"])>np.asarray(px["scores"])+2.e-6)):
                raise ValueError(f"{iid}: joint A0 does not share native A0 candidate boxes and classes")
            result[iid]=dict(id=iid,gt=gt,pred=px)
    if list(result)!=list(ds.ids):
        raise ValueError("Incomplete A0 native evaluation")
    return result


def full_ap(w, rows):
    preds=[{k:np.asarray(v) for k,v in r["pred"].items()} for r in rows.values()]
    truths=[{k:np.asarray(v) for k,v in r["gt"].items()} for r in rows.values()]
    return 100*w.detection_map(preds,truths)[0]


def paired_results(cache, joint, native, ids):
    from evidence import match_instances,teacher_gate
    names=("A0_native","A0_joint","teacher_native")
    stats={name:Counter() for name in names}
    pairs=[("A0_joint","A0_native"),("teacher_native","A0_native"),("teacher_native","A0_joint")]
    pair_rows={f"{a}_vs_{b}":{g:{"gained":[],"lost":[]} for g in ("all","tiny","crowded")}
               for a,b in pairs}
    replay={}
    for iid in ids:
        cr=cache[iid];jr=joint[iid];nr=native[iid]
        if not same_gt(cr["gt"],jr["gt"]) or not same_gt(nr["gt"],jr["gt"]):
            raise ValueError(f"{iid}: unmatched ground truth")
        preds=(nr["pred"],jr["pred"],cr["views"]["original"])
        gts=(nr["gt"],jr["gt"],cr["gt"])
        hits={n:match_instances(p,g) for n,p,g in zip(names,preds,gts)}
        objs=cr["instances"]
        if len(objs)!=len(jr["gt"]["labels"]):
            raise ValueError(f"{iid}: wrong instance count")
        for i,obj in enumerate(objs):
            if (obj["gt_index"]!=i or obj["label"]!=jr["gt"]["labels"][i] or obj["points_512"]<0 or
                    obj["matches"]["original"]!=hits["teacher_native"].get(i)):
                raise ValueError(f"{iid}/{i}: teacher evidence does not reproduce original-view matching")
        boxes=np.asarray(jr["gt"]["boxes"],np.float32).reshape(-1,4)
        areas=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
        overlaps=np.maximum(0,np.minimum(boxes[:,None,2:],boxes[None,:,2:])-
                            np.maximum(boxes[:,None,:2],boxes[None,:,:2])).prod(axis=2)
        np.fill_diagonal(overlaps,0)
        rows={"all":list(range(len(objs))),"tiny":[i for i,o in enumerate(objs) if o["tiny"]],
              "crowded":np.flatnonzero(np.any(overlaps>=.5*areas[:,None],axis=1)).tolist()}
        for name,p in zip(names,preds):
            n_pred=int((np.asarray(p["scores"])>=.5).sum())
            st=stats[name]
            st["predictions"]+=n_pred
            st["FP"]+=n_pred-len(hits[name])
            for key,indices in rows.items():
                st[key+"_total"]+=len(indices)
                st[key+"_hits"]+=sum(i in hits[name] for i in indices)
        for new,old in pairs:
            values=pair_rows[f"{new}_vs_{old}"]
            for key,indices in rows.items():
                for i in indices:
                    was=i in hits[old]; now=i in hits[new]
                    if was!=now:
                        values[key]["gained" if now else "lost"].append({
                            "id":iid,"gt_index":i,"label":objs[i]["label"],"points_512":objs[i]["points_512"]})
    for key,groups in pair_rows.items():
        for g in groups.values():
            for direction in ("gained","lost"):
                g[direction+"_count"]=len(g[direction])
                g[direction+"_with_points_512"]=sum(r["points_512"]>0 for r in g[direction])
    for name,r in (("A0_native",native),("A0_joint",joint)):
        replay[name]=teacher_gate(cache,r,ids)
        changes=pair_rows[f"teacher_native_vs_{name}"]["tiny"]
        g=replay[name]
        if (changes["gained_count"],changes["lost_count"],changes["gained_with_points_512"])!=(
                g["gain_count"],g["loss_count"],g["gained_with_points_512"]):
            raise ValueError(f"{name}: gate does not reproduce per-instance transitions")
    for m in stats.values():
        m["FN"]=m["all_total"]-m["all_hits"]
        m["TP"]=m["all_hits"]
    return stats,pair_rows,replay


def compare(run_dir, winner):
    sys.path.insert(0,os.environ["WSP_BASE_CODE"])
    import run_wsp as w
    from run_pilot import WINNER
    from pilot_data import digest_ids

    root=Path(run_dir); get=lambda p: json.loads(p.read_bytes())
    split=get(root/"split.json")
    ids=split["teacher_dev"]
    fit,val=w.split_ids(w.DATA,42,.8)
    if (len(ids)!=len(set(ids)) or len(ids)!=200 or not set(ids)<=set(fit)
            or set(ids)&set(val) or set(ids)&set(split["teacher_train"]) or len(set(split["teacher_train"]))!=1058
            or set(ids+split["teacher_train"])!=set(fit) or set(split["validation"])!=set(val)):
        raise ValueError("Teacher dev must be 200 images strictly inside the original training partition")
    teacher_file=root/"teacher_dev.jsonl.gz"; joint_file=root/"A0_teacher_dev.jsonl.gz"
    joint=json_rows(joint_file,ids); cache=json_rows(teacher_file,ids)
    joint_ref=get(root/"A0_teacher_dev.json"); joint_sha=w.sha(joint_file)
    if joint_sha!=joint_ref["ledger_sha256"] or w.sha(winner)!=WINNER:
        raise ValueError("A0 checkpoint or joint ledger hash mismatch")
    teacher_dir=root/"teacher"; history=get(teacher_dir/"history.json")
    evaluations=[r for r in history if "dev" in r]
    if not evaluations: raise ValueError("No completed teacher dev evaluations")
    chosen=max(evaluations,key=lambda r:(r["dev"]["tiny_hits"],r["dev"]["map50"]))
    best=torch.load(teacher_dir/"best.pth",map_location="cpu",weights_only=True,mmap=True)
    if (best["epoch"]!=chosen["epoch"] or best["metrics"]!=chosen["dev"] or best["metrics"]["images"]!=len(ids)
            or best["config"]["split_sha256"]!=w.sha(root/"split.json")):
        raise ValueError("Best teacher checkpoint and selected training history do not match")
    del best
    torch.manual_seed(42); torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    state=w.load_checkpoint(winner);cfg=state["args"]
    if cfg["canvas"]!=512 or cfg["score_threshold"]!=.05 or cfg["nms_iou"]!=.6 or state["joint_recipe"]!=w.RULE:
        raise ValueError("Unexpected A0 configuration")
    model=w.checked_model(state["model"]); del state
    ds=w.VOCMultiTask(w.DATA,ids,False,canvas=512,with_original=True)
    native=native_predictions(w,model,cfg,ds,joint); del model
    stats,changes,gates=paired_results(cache,joint,native,ids)
    stats={k:dict(v) for k,v in stats.items()}
    for name,rows in (("A0_native",native),("A0_joint",joint)):
        stats[name].update(map50=full_ap(w,rows),map50_source="all retained candidates at native score > .05")
    teacher_metrics=chosen["dev"]
    stats["teacher_native"].update(map50=float(teacher_metrics["map50"]),map50_source="selected epoch, teacher/history.json full-candidate FP32 dev evaluation")
    j=stats["A0_joint"]
    for subset,tag in (("tiny","tiny_detect"),("crowded","crowd_detect")):
        if [j[subset+"_hits"],j[subset+"_total"]]!=joint_ref["metrics"]["targets"][tag]:
            raise ValueError(f"{subset}: mismatch with saved A0 joint summary")
    if (not math.isclose(stats["A0_joint"]["map50"],joint_ref["metrics"]["map50"],abs_tol=1e-8)
            or stats["teacher_native"]["tiny_hits"]!=teacher_metrics["tiny_hits"]
            or stats["teacher_native"]["tiny_total"]!=teacher_metrics["tiny_total"]):
        raise ValueError("Replicated AP or tiny counts disagree with paired sources")
    gate_path=root/"teacher_gate.json"
    if gate_path.exists() and gates["A0_joint"]!=get(gate_path):
        raise ValueError("Teacher-vs-joint qualification gate differs from the original run")
    result=dict(images=len(ids),image_ids_sha256=digest_ids(ids),split="teacher_dev",teacher_epoch=chosen["epoch"],
                precision="FP32",A0_canvas=512,teacher_canvas=640,A0_native_forward_images=200,
                threshold={"score_min":.5,"iou_min":.5,"native_candidate_score_min_exclusive":.05,"nms_iou":.60},
                subsets={"tiny":"Original-view gate GT area / image area < .01",
                         "crowded":"At least half the GT box area intersects one other annotated box",
                         "points_512":"Actual FCOS assignments for the 512 student grid from cached teacher evidence"},
                metrics_percent_except_counts=stats,paired=changes,teacher_vs_A0_gates=gates,
                original_qualification_gate="A0_joint",A0_native_gate_role="diagnostic comparison",
                sha256={"A0_checkpoint":WINNER,"joint_ledger":joint_sha,"teacher_cache":w.sha(teacher_file),
                        "teacher_checkpoint":w.sha(teacher_dir/"best.pth"),"teacher_history":w.sha(teacher_dir/"history.json"),
                        "split":w.sha(root/"split.json")})
    w.save_json(root/"teacher_native_comparison.json",result)
    print(json.dumps({"epoch":chosen["epoch"],"models":stats},ensure_ascii=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir",type=Path,default=HERE/"run")
    cli.add_argument("--winner",type=Path,default=DEFAULT_WINNER)
    args=cli.parse_args()
    compare(args.run_dir,args.winner)
