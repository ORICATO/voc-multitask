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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-labels-only",action="store_true")
    parser.add_argument("--project",type=Path,default=PROJECT)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--folder",type=Path,default=HERE)
    args = parser.parse_args()
    train,val,truth,audit = labels_from_source(args.project)
    save(args.folder/"annotation_audit.json",audit)
    print("Annotation conflicts", {s:d["conflict_image_class_pairs"] for s,d in audit["splits"].items()},flush=True)
    if not args.audit_labels_only:
        verify_all(args,train,val,truth,audit)


if __name__ == "__main__":
    main()
