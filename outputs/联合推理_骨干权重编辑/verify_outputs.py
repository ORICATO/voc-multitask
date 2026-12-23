"""Independently audit the VOC labels, physical checkpoints, and per-image evaluation records."""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VOC_PROJECT", Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))
SOURCE = Path(os.environ.get("VOC_BASE", HERE.parents[1] / "tmp/epoch21_cloud_review/best_epoch21_model.pth"))
CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse "
           "motorbike person pottedplant sheep sofa train tvmonitor").split()
NAMES = ["small_thin", "crowded", "confusion", "coverage", "imaging", "task_preserve"]
COND = ["dark", "contrast", "blur", "noise"]
RULE = {"cls":"box_and_mask", "det":"box_mask", "seg":"image_and_box"}
BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
RULE_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1<<20), b""):
            digest.update(block)
        return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    buf = path.with_suffix(".partial")
    buf.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    buf.replace(path)


def labels_from_source(project):
    data = project/"VOCdataset"
    ids = sorted((data/"split_trainval.txt").read_text(encoding="utf-8-sig").split())
    require(len(ids)==len(set(ids))==1573, "Unexpected 1573-image source split")
    random.Random(42).shuffle(ids)
    n = round(.8*len(ids))
    train, val = ids[:n], ids[n:]
    recorded = (project/"第21轮 Cloud Studio 验证"/"val_ids.txt").read_text(encoding="utf-8-sig").split()
    require(val == recorded and len(train)==1258 and len(val)==315, "Source validation ID mismatch")
    base = data/"trainval"
    labels = {i:[] for i in ids}
    class_digest = hashlib.sha256()
    for name in CLASSES:
        raw = (base/"trainval_classification"/f"{name}_trainval.txt").read_bytes()
        class_digest.update(name.encode()+b"\0"+raw)
        entries = [line.split() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
        table = {k:int(v) for k,v in entries}
        require(len(table)==len(entries) and set(ids)<=set(table), f"Invalid classification file {name}")
        for iid in ids:
            require(table[iid] in (-1,0,1), f"Unknown class label {iid}/{name}")
            labels[iid].append(table[iid])
    audit = {"definition":"Explicit classification label -1 while the same image and class has a detection XML box or a positive number of semantic pixels. Label 0 and mask 255 are excluded.",
             "classification_sha256_name_and_bytes":class_digest.hexdigest(), "seed":42, "train_ratio":.8,
             "source_list_sha256":sha(data/"split_trainval.txt"), "splits":{}}
    validation = {}
    for split,subset in [("train",train),("validation",val)]:
        conflicts = []
        digester = hashlib.sha256()
        summary = Counter()
        for iid in subset:
            xml_path = base/"trainval_annotations"/f"{iid}.xml"
            mask_path = base/"trainval_segmentations"/f"{iid}.png"
            raw = xml_path.read_bytes()
            root = ET.fromstring(raw)
            with Image.open(mask_path) as img:
                width,height = img.size
                hist = np.bincount(np.asarray(img).ravel(), minlength=256)
            require((width,height)==(int(root.findtext("size/width")),int(root.findtext("size/height"))), iid)
            require(len(hist)==256 and not hist[21:255].any(), f"Unknown semantic ID {iid}")
            boxes,classes = [],[]
            for obj in root.findall("object"):
                classes.append(CLASSES.index(obj.findtext("name"))+1)
                boxes.append([int(obj.findtext("bndbox/"+k))-(j<2)
                              for j,k in enumerate(("xmin","ymin","xmax","ymax"))])
            counts = Counter(classes)
            for c,y in enumerate(labels[iid],1):
                if y == -1 and (counts[c] or hist[c]):
                    conflicts.append({"image_id":iid,"class":CLASSES[c-1],"classification":int(y),
                                      "det_boxes":counts[c],"seg_pixels":int(hist[c])})
                summary["negative_with_box"] += int(y == -1 and counts[c]>0)
                summary["negative_with_mask"] += int(y == -1 and hist[c]>0)
                summary["ignored_labels"] += int(y == 0)
            digester.update(iid.encode()+b"\0"+hashlib.sha256(raw).digest()+bytes.fromhex(sha(mask_path)))
            if split == "validation":
                validation[iid] = {"y":labels[iid],"boxes":np.asarray(boxes).reshape(-1,4),
                                   "labels":np.asarray(classes),"hist":hist[:21],"pixels":width*height}
        audit["splits"][split] = {"images":len(subset),"conflict_image_class_pairs":len(conflicts),
                                  "counts":dict(summary),"conflicts":conflicts,
                                  "xml_mask_sha256_ordered":digester.hexdigest(),
                                  "ordered_ids_sha256":hashlib.sha256("\n".join(subset).encode()).hexdigest()}
    return train,val,validation,audit


def verify_all(args, train, val, truth, audit):
    import torch
    from run_wsp import summarize
    require(sha(args.source)==BASE_SHA, "Wrong epoch-21 model")
    reference=torch.load(args.source,map_location="cpu",weights_only=True)["model"]
    checked={}
    for name in NAMES:
        path=args.folder/"权重"/f"{name}.pth"
        record=read(path.with_suffix(".json"))
        require(sha(path)==record["sha256"],name)
        other=torch.load(path,map_location="cpu",weights_only=True)["model"]
        require(other.keys()==reference.keys(),name)
        changed={k:int((reference[k]!=v).sum()) for k,v in other.items() if not torch.equal(reference[k],v)}
        require(changed and all(k.startswith("backbone.") for k in changed),name)
        require(changed=={k:v["changed"] for k,v in record["changes"].items()},name)
        checked[name]=changed
    metrics={}
    for name in ["baseline"]+NAMES:
        conditions=["clean"]+(COND if name in ("baseline","imaging") else [])
        for cond in conditions:
            path=args.folder/"评估"/f"{name}_{cond}.jsonl.gz"
            rec=read(args.folder/"评估"/f"{name}_{cond}.json")
            require(sha(path)==rec["evidence_sha256"],str(path))
            with gzip.open(path,"rt",encoding="utf8") as f:
                rows=[json.loads(line) for line in f]
            require([r["id"] for r in rows]==val,str(path))
            for r in rows:
                gt=truth[r["id"]]
                require(r["y"]==gt["y"] and np.array_equal(r["gt"]["labels"],gt["labels"]),r["id"])
                require(np.allclose(np.asarray(r["gt"]["boxes"]).reshape(-1,4),gt["boxes"],atol=.001),r["id"])
                cm=np.zeros(441,"int64");cm[r["cm"][0]]=r["cm"][1]
                require(np.array_equal(cm.reshape(21,21).sum(1),gt["hist"]),r["id"])
            scores=summarize(rows)
            for k in ("macro_f1","map50","miou","mean"):
                require(math.isclose(scores[k],rec[k],abs_tol=1e-9),str(path))
            metrics[name+"_"+cond]={k:rec[k] for k in ("macro_f1","map50","miou","mean")}
    save(args.folder/"verification.json",{"n":len(val),"changed":checked,"metrics":metrics,
         "base_sha256":BASE_SHA,"task_heads_identical":True,"train_val_overlap":len(set(train)&set(val))})
    print("Verified",len(metrics),"evaluations and",len(checked),"checkpoints",flush=True)


def iou_matrix(boxes, gt):
    left = np.maximum(boxes[:,None,:2], gt[None,:,:2])
    right = np.minimum(boxes[:,None,2:], gt[None,:,2:])
    inter = np.maximum(right-left,0).prod(2)
    a = (boxes[:,2:]-boxes[:,:2]).prod(1)
    b = (gt[:,2:]-gt[:,:2]).prod(1)
    return inter / np.maximum(a[:,None]+b[None,:]-inter,1.e-12)


def evaluate(folder, name, cond, val, truth):
    prefix = folder/"评估"/f"{name}_{cond}"
    source, manifest = prefix.with_suffix(".jsonl.gz"), read(prefix.with_suffix(".json"))
    with gzip.open(source, "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    require([r["id"] for r in rows]==val, f"{prefix.name}: image order")
    require(manifest["evidence_sha256"]==sha(source) and manifest["checkpoint"]==name and
            manifest["condition"]==cond and manifest["n"]==len(val), f"{prefix.name}: manifest")
    det = defaultdict(list)
    n_gt = Counter()
    tp, fp, fn = np.zeros((3,20),int)
    cm = np.zeros((21,21),dtype=np.int64)
    group_totals = {k:[0,0] for k in ("small_cls","crowd_detect","tiny_detect")}
    small_seg = []
    for image,row in enumerate(rows):
        iid = row["id"]
        tr = truth[iid]
        y = np.array(row["y"])
        cls = np.asarray(row["cls"])
        require(np.array_equal(y,tr["y"]) and cls.dtype==bool and cls.shape==(20,), iid+" classification")
        tp += cls & (y==1)
        fp += cls & (y==-1)
        fn += ~cls & (y==1)
        box = np.array(row["gt"]["boxes"]).reshape(-1,4)
        lab = np.array(row["gt"]["labels"],dtype=int)
        require(np.array_equal(lab,tr["labels"]) and box.shape==tr["boxes"].shape and
                np.allclose(box,tr["boxes"],rtol=0,atol=.001), iid+" XML")
        p = row["pred"]
        b = np.asarray(p["boxes"],float).reshape(-1,4)
        s, c = np.asarray(p["scores"]),np.asarray(p["labels"],dtype=int)
        require(len(b)==len(c)==len(s) and len(b)<=100 and np.isfinite(b).all() and
                ((s>=0)&(s<=1)).all() and ((c>=1)&(c<=20)).all(), iid+" prediction")
        n_gt.update(lab.tolist())
        overlap = iou_matrix(b,box)
        assigned = set()
        for j in np.argsort(-s,kind="stable"):
            possible = np.flatnonzero(lab==c[j])
            target = None
            if possible.size:
                k = possible[np.argmax(overlap[j,possible])]
                if overlap[j,k]>=.5:
                    target = int(k)
            det[int(c[j])].append((float(s[j]), image, int(j), target))
            if s[j]>=.5 and target is not None:
                assigned.add(target)
        idx,counts = (np.asarray(z,dtype=np.int64) for z in row["cm"])
        require(len(idx)==len(set(idx.tolist()))==len(counts) and ((idx>=0)&(idx<441)).all()
                and (counts>0).all(), iid+" sparse confusion")
        per = np.zeros(441,np.int64); per[idx] = counts; per = per.reshape(21,21)
        require(np.array_equal(per.sum(1),tr["hist"]), iid+" source mask histogram")
        cm += per
        freq = per.sum(1)
        union = freq+per.sum(0)-per.diagonal()
        sel = np.flatnonzero((freq>0)&(freq<.01*freq.sum())&(np.arange(21)>0))
        small_seg.extend((per.diagonal()[sel]/union[sel]).tolist())
        areas = np.prod(box[:,2:]-box[:,:2],axis=1)
        tiny = np.flatnonzero(areas/tr["pixels"]<.01)
        cover = np.maximum(np.minimum(box[:,None,2:],box[None,:,2:])-
                           np.maximum(box[:,None,:2],box[None,:,:2]),0).prod(2)/areas[:,None]
        np.fill_diagonal(cover,0)
        crowd = np.flatnonzero(cover.max(1)>=.5) if len(areas) else []
        small = [k for k in range(20) if y[k]==1 and np.any(lab==k+1)
                 and areas[lab==k+1].max()<.05*tr["pixels"]]
        expected = {"tiny_detect":[sum(k in assigned for k in tiny),len(tiny)],
                    "crowd_detect":[sum(k in assigned for k in crowd),len(crowd)],
                    "small_cls":[sum(bool(cls[k]) for k in small),len(small)]}
        for key,pair in expected.items():
            require(pair==row[key],iid+" "+key)
            group_totals[key] = [a+b for a,b in zip(group_totals[key],pair)]
    aps = []
    for c in range(1,21):
        claimed,precisions = set(),[]
        # Match each prediction to the highest-IoU same-class GT before duplicate rejection.
        for rank,(_,im,_,k) in enumerate(sorted(det[c],key=lambda v:(-v[0],v[1],v[2])),1):
            hit = k is not None and (im,k) not in claimed
            if hit:
                claimed.add((im,k))
            precisions.append((hit,len(claimed)/rank))
        envelope, area = 0.,0.
        for hit,prec in reversed(precisions):
            envelope=max(envelope,prec)
            if hit:
                area += envelope
        aps.append(area/n_gt[c] if n_gt[c] else 0.)
    f1 = np.divide(2*tp,2*tp+fp+fn,out=np.zeros(20,float),where=(2*tp+fp+fn)>0)
    iou = cm.diagonal() / (cm.sum(0)+cm.sum(1)-cm.diagonal())
    scores = dict(macro_f1=float(100*np.mean(f1)),map50=float(100*np.mean(aps)),miou=float(100*iou.mean()))
    scores["mean"] = float(np.mean(list(scores.values())))
    targets = dict(**group_totals,small_seg_mean_iou_pct=100*np.mean(small_seg),small_seg_n=len(small_seg),
                   chair_as_sofa=int(cm[9,18]),sofa_as_chair=int(cm[18,9]),
                   weak_cls_macro_f1=100*f1[[4,8,10,15]].mean(),
                   classification_fp=int(fp.sum()),classification_fn=int(fn.sum()),
                   foreground_as_background=int(cm[1:,0].sum()))
    for k,v in scores.items():
        require(abs(v-manifest[k])<1e-8, f"{prefix.name}: {k} {v} versus {manifest[k]}")
    require(set(targets)==set(manifest["targets"]) and all(np.allclose(v,manifest["targets"][k],
            rtol=0,atol=1e-8) for k,v in targets.items()),prefix.name+" target aggregates")
    return dict(scores=scores,targets=targets,n=len(rows),records_sha256=manifest["evidence_sha256"],
                per_class_ap_percent=[100*a for a in aps])


def verify_all(args,train,val,truth,audit):
    import torch
    torch.set_num_threads(4)
    folder = args.folder
    pairs = [(n,"clean") for n in ["baseline",*NAMES]]+[(n,s) for n in ("baseline","imaging") for s in COND]
    missing = [f"{n}_{s}" for n,s in pairs if not (folder/"评估"/f"{n}_{s}.json").is_file()]
    require(not missing,"Incomplete evaluations: "+", ".join(missing))
    require(sha(args.source)==BASE_SHA,"Unexpected original checkpoint SHA")
    baseline = torch.load(args.source,map_location="cpu",mmap=True,weights_only=True)
    require(baseline["epoch"]==20 and baseline["args"]["seed"]==42 and baseline["args"]["train_ratio"]==.8,
            "Unexpected source epoch or split parameters")
    rule_file = args.project/"三任务综合优化_单次前向"/"overall_rules.py"
    require(sha(rule_file)==RULE_SHA,"Unexpected joint inference source")
    source = baseline["model"]
    weights,calibration = {},{}
    for name in NAMES:
        path = folder/"权重"/(name+".pth")
        meta = read(path.with_suffix(".json"))
        actual = sha(path)
        require(actual==meta["sha256"] and meta["base_sha256"]==BASE_SHA and
                meta["checkpoint"]==path.name and meta["all_other_tensors_identical"], name+" manifest")
        checkpoint = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        state = checkpoint["model"]
        require(checkpoint["source_sha256"]==BASE_SHA and checkpoint["epoch"]==20 and
                checkpoint["args"]==baseline["args"] and checkpoint["backbone_edit"]==name and
                checkpoint["joint_recipe"]==RULE and set(state)==set(source),name+" full checkpoint")
        differences = {}
        for k,v in source.items():
            t = state[k]
            require(v.dtype==t.dtype and v.shape==t.shape,name+"/"+k+" shape/dtype")
            if not torch.equal(t,v):
                require(k.startswith("backbone.") and t.is_floating_point() and torch.isfinite(t).all(),
                        name+"/"+k+" invalid actual change")
                delta = t-v
                count = int(delta.count_nonzero())
                rel = float(delta.norm()/v.norm().clamp_min(1e-12))
                differences[k]=dict(changed=count,relative_l2=rel)
        require(differences and set(differences)==set(meta["changes"]),name+" actual change list")
        for k,d in differences.items():
            m=meta["changes"][k]
            require(d["changed"]==m["changed"] and math.isclose(d["relative_l2"],m["relative_l2"],rel_tol=2e-5),
                    name+"/"+k+" actual changes vs manifest")
        weights[name]=dict(sha256=actual,tensors=len(state),changes=differences)
        del state,checkpoint
    for group in ("robust","semantic","spatial"):
        path = folder/"校准"/(group+".json")
        info = read(path)
        selections = {group:info["calibration_ids"]} if group!="spatial" else {
            k:[v["id"] for v in info[k]["images"]] for k in ("small_thin","crowded")}
        for k,ids in selections.items():
            require(ids and len(ids)==len(set(ids)) and set(ids)<=set(train),k+" recorded calibration IDs")
            calibration[k]=dict(images=len(ids),overlap_with_validation=len(set(ids)&set(val)),file_sha256=sha(path))
    evidence = {f"{name}_{cond}":evaluate(folder,name,cond,val,truth) for name,cond in pairs}
    prior_path = args.historical
    archived = read(prior_path)
    require(archived["n"]==315 and archived["checkpoint_sha256"]==BASE_SHA and archived["rules"]==RULE,
            "Historical reference metadata")
    prior_diff = {s:{k:evidence["baseline_"+s]["scores"][k]-archived["metrics_percent"][s][before]
                     for k,before in (("macro_f1","macro_f1"),("map50","mAP50"),("miou","mIoU"),("mean","mean"))}
                  for s in ["clean",*COND]}
    result=dict(passed=True,source_checkpoint_sha256=BASE_SHA,joint_rules_sha256=RULE_SHA,recipe=RULE,
                verified_files={p.name:sha(p) for p in
                                (folder/"run_wsp.py", folder/"spatial_edits.py", folder/"semantic_edits.py",
                                 folder/"robust_edits.py", folder/"verify_outputs.py",folder/"annotation_audit.json")},
                train_images=len(train),validation_images=len(val),weight_files=weights,
                calibration_train_only=calibration,annotation_conflicts={s:v["conflicts"] for s,v in audit["splits"].items()},
                evaluations=evidence,prior_baseline_reference_sha256=sha(prior_path),prior_baseline_delta_percent=prior_diff,
                segmentation_evidence="Per-image sparse GT-by-pred confusion matrices; every GT row total was checked against the original indexed PNG. These records support exact metric recomputation, not pixel-coordinate replay.")
    save(folder/"verification.json",result)
    print(f"Verified {len(weights)} full weights, {len(evidence)} evaluations and the annotation audit.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-labels-only",action="store_true")
    parser.add_argument("--project",type=Path,default=PROJECT)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--folder",type=Path,default=HERE)
    parser.add_argument("--historical",type=Path,default=HERE.parent/"第21轮原权重联合推理_成像条件对照.json")
    args = parser.parse_args()
    train,val,truth,audit = labels_from_source(args.project)
    save(args.folder/"annotation_audit.json",audit)
    print("Annotation conflicts", {s:d["conflict_image_class_pairs"] for s,d in audit["splits"].items()},flush=True)
    if not args.audit_labels_only:
        verify_all(args,train,val,truth,audit)


if __name__ == "__main__":
    main()
