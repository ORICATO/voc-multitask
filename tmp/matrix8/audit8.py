"""Audit the fixed physical and inference ablations from per-image Cloud Studio records.

Usage: py -3.12 audit8.py <matrix8-results.zip> <new-result-directory> [--project <course-root>]
The CSV scores use a 0–100 scale. JSON component scores use a 0–1 scale.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

COURSE = Path("大作业")
NEW = ("backbone", "bias", "backbone_seg", "bias_seg", "combined")
# Order of bits: trained C5-channel edit, pottedplant classifier bias, and background bias.
WEIGHTS = {
    "original": (0,0,0), "backbone": (1,0,0), "bias": (0,1,0), "seg": (0,0,1),
    "plant": (1,1,0), "backbone_seg": (1,0,1), "bias_seg": (0,1,1), "combined": (1,1,1)
}
STORED = {"original":"original", "plant":"edited", "seg":"selected"}
SPLITS = ("dev", "hold")
CLASSES = ("native", "other_only", "identity", "box_and_mask")
RECIPE = {"native": (0,0,0,0), "plant_assist": (1,0,0,0), "joint": (1,1,1,1)}
METRICS = ("macro_f1", "mAP50", "mIoU", "mean")
PLANT = 15


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def equal(a, b, where):
    if isinstance(b, dict):
        require(a.keys()==b.keys(), where+" keys")
        for key in b:
            equal(a[key], b[key], where+" "+key)
    elif isinstance(b,list):
        require(len(a)==len(b),where+" length")
        for x,y in zip(a,b,strict=True):
            equal(x,y,where)
    elif isinstance(b,float):
        require(np.isclose(a,b,rtol=0,atol=1e-10),where)
    else:
        require(a==b,where)


def check_manifest(directory):
    summary = load(directory/"output/summary.json")
    for item,digest in summary["artifacts"].items():
        require(Path(item).name==item and sha(directory/"output"/item)==digest, "manifest "+item)
    return summary


def prepare_row(row, masks):
    key=row["id"]
    y=np.asarray(row["class_labels"])
    prob=np.asarray(row["class_probabilities"])
    require(y.shape==(20,) and np.isin(y,[-1,0,1]).all() and prob.shape==(20,) and np.isfinite(prob).all() and ((0<=prob)&(prob<=1)).all(),key+" inputs")
    native=np.asarray(row["cls"]["native"])
    assisted=np.asarray(row["cls"]["identity"])
    joint=np.asarray(row["cls"]["box_and_mask"])
    boxes=np.asarray(row["boxes"]).reshape(-1,4)
    lab=np.asarray(row["box_classes"],dtype=int)
    raw,cal=(np.asarray(row["det"][k]) for k in ("identity","box_mask"))
    require(len(boxes)==len(lab)==len(raw)==len(cal) and np.isfinite(boxes).all() and ((1<=lab)&(lab<=20)).all(),key+" boxes")
    require(np.all((cal>=raw*.65-2e-7)&(cal<=raw+2e-7)),key+" scores")
    support=np.zeros(20)
    np.maximum.at(support,lab-1,raw)
    expected=prob>=.5
    require(np.array_equal(native,expected),key+" native classification")
    expected[PLANT]|=support[PLANT]>=.5
    require(np.array_equal(assisted,expected) and joint.shape==(20,) and joint[PLANT]==assisted[PLANT] and not np.any(assisted & ~joint),key+" joined classification")
    high=support>=.75
    high[PLANT]=False
    require(joint[high].all() and np.all(~(joint&~assisted)|(support>=.4)),key+" fusion thresholds")
    other=joint.copy()
    other[PLANT]=native[PLANT]
    row["cls"]["other_only"]=other.tolist()
    for name in ("identity","image_and_box"):
        ids,counts=row["seg"][name]
        mat=np.zeros(441,dtype=np.int64)
        require(len(set(ids))==len(ids)==len(counts) and all(0<=i<441 for i in ids) and all(c>0 for c in counts),key+" sparse mask")
        mat[ids]=counts
        require(np.array_equal(mat.reshape(21,21).sum(1),masks[key]),key+" mask histogram")
    return row


def components(rows, detection_map):
    y=np.asarray([r["class_labels"] for r in rows])
    small=np.asarray([r["small"] for r in rows])
    out={part:{} for part in ("cls","det","seg")}
    for name in CLASSES:
        pred=np.asarray([r["cls"][name] for r in rows])
        tp=(pred & (y==1)).sum(0)
        fp=(pred & (y==-1)).sum(0)
        fn=(~pred & (y==1)).sum(0)
        f1=2*tp/np.maximum(1,2*tp+fp+fn)
        plant=dict(tp=int(tp[PLANT]), fp=int(fp[PLANT]), fn=int(fn[PLANT]), f1=float(f1[PLANT]),
                   small_n=int(small.sum()), small_tp=int((small & pred[:,PLANT]).sum()))
        out["cls"][name]=dict(macro_f1=float(f1.mean()), class_f1=f1.tolist(),plant=plant)
    gt=[{"labels":r["gt_classes"],"boxes":np.asarray(r["gt_boxes"]).reshape(-1,4)} for r in rows]
    for name in ("identity","box_mask"):
        pred=[{"labels":r["box_classes"],"boxes":np.asarray(r["boxes"]).reshape(-1,4),
               "scores":np.asarray(r["det"][name])} for r in rows]
        m,per=detection_map(pred,gt)
        out["det"][name]=dict(mAP50=m, class_ap50=per)
    for name in ("identity","image_and_box"):
        mat=np.zeros(441, dtype=np.int64)
        for r in rows:
            idx,c=r["seg"][name]
            mat[idx]+=c
        mat=mat.reshape(21,21)
        d=mat.diagonal()
        u=mat.sum(0)+mat.sum(1)-d
        iou=np.divide(d,u,out=np.full(21,np.nan),where=u>0)
        out["seg"][name]=dict(mIoU=float(np.nanmean(iou)),class_iou=[float(x) if ok else None for x,ok in zip(iou,u>0)])
    return out


def get_score(parts, bits, n):
    assist,other,rerank,fuse_seg=bits
    cls=CLASSES[2*assist+other]
    rec={"n":n,**parts["cls"][cls],**parts["det"]["box_mask" if rerank else "identity"],
         **parts["seg"]["image_and_box" if fuse_seg else "identity"]}
    rec["mean"]=sum(rec[m] for m in METRICS[:3])/3
    return rec


def write_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        table=csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def audit(project,stage):
    sys.path.insert(0,str(project/"基线（不包括权重）/_train"))
    from metrics import detection_map
    overall=project/"三任务综合优化_单次前向"
    six=overall/"权重编程消融实验"
    seven=project/"跨类别权重编程实验/分割头编辑"
    sources,summary_map={},{}
    for directory in (six,seven,stage):
        summary=check_manifest(directory)
        summary_map[directory]=summary
        if directory!=stage:
            require(sha(directory/"output/summary.json")==load(directory/"verification.json")["summary_sha256"],"previous verification "+str(directory))
        for filename,digest in summary["artifacts"].items():
            if filename.endswith(".jsonl"):
                sources[str(directory.name if directory!=stage else "本次云端补测")+"/"+filename]=digest
    proto=load(stage/"output/protocol.json")
    ref=load(six/"output/protocol.json")
    split_path=project/"原图盆栽识别_权重编辑与检测辅助/results/split.json"
    splits=load(split_path)
    order=(project/"第21轮 Cloud Studio 验证/val_ids.txt").read_text(encoding="utf-8-sig").split()
    ids={s:splits[s] for s in SPLITS}
    require((len(ids["dev"]),len(ids["hold"]),len(set(ids["dev"]+ids["hold"])))==(157,158,315),"unique IDs")
    require(proto["official_order"]==order==summary_map[six]["official_order"] and set(order)==set(ids["dev"]+ids["hold"]),"official order")
    require(all(ids[s]==proto[s+"_ids"]==ref[s+"_ids"] for s in SPLITS),"partition")
    require(proto["base_sha256"]==ref["checkpoints"]["original"]["sha256"] and proto["plant_sha256"]==ref["checkpoints"]["edited"]["sha256"],"checkpoint provenance")
    require(proto["patch_sha256"]==sha(seven/"output/selected_delta.pt") and proto["joint_sha256"]==sha(overall/"output/selection.json"),"frozen inputs")
    require(sha(split_path)==proto["split_sha256"] and sha(seven/"output/selection.json")==proto["seg_selection_sha256"],"fixed inputs")
    require(proto["cases"] == {w:[name for bit,name in zip(WEIGHTS[w],("C5","plant_bias","seg")) if bit] for w in NEW},"physical factors")
    edit=proto["physical_edits"]
    require(edit["plant_and_seg_disjoint"] and edit["plant_bias_index"]==15 and edit["seg_index"]==0 and edit["seg_delta"]==-1. and edit["state_tensor_count"]==437,"edit protocol")
    require(proto["recipes"]==ref["recipes"] and proto["settings"]==summary_map[six]["settings"],"locked scoring settings")
    require(sha(six/"ablation6.py")==proto["source_sha256"]["ablation6.py"],"shared collection implementation")
    latest=summary_map[stage]
    require(latest["protocol_sha256"]==sha(stage/"output/protocol.json") and latest["scores"].keys()==set(NEW),"new cases and protocol")
    require(sha(stage/"run8.py")==proto["source_sha256"]["run8.py"],"cloud script hash")
    require(sha(overall/"overall_rules.py")==proto["source_sha256"]["overall_rules.py"] and sha(overall/"overall5.py")==proto["source_sha256"]["overall5.py"],"unchanged scoring and rules")
    lines=(stage/"cloud.log").read_text(encoding="utf-8").splitlines()
    fwdlines=[l for l in lines if l.startswith("FORWARD ")]
    expected=[]
    for weight in NEW:
        for s in SPLITS:
            tag=weight+"_"+s
            batches=[min(8,len(ids[s])-i) for i in range(0,len(ids[s]),8)]
            require(latest["forward_batch_sizes"][tag]==batches,"batch sizes "+tag)
            expected.extend(f"FORWARD {tag} {i} {n}" for i,n in enumerate(np.cumsum(batches),1))
    require(expected==fwdlines and len(expected)==200 and any(l.startswith("MATRIX8_DONE") for l in lines),"completion")
    masks={}
    for iid in order:
        with Image.open(project/"VOCdataset/trainval/trainval_segmentations"/(iid+".png")) as im:
            pixels=np.asarray(im).ravel()
        masks[iid]=np.bincount(pixels[pixels!=255],minlength=21)
    # Check every archive's ground truth against its paired baseline before scoring.
    reference={}
    for s in SPLITS:
        for line in (six/"output"/("original_"+s+".jsonl")).read_bytes().splitlines():
            r=json.loads(line)
            reference[r["id"]]=[r[k] for k in ("class_labels","small","gt_classes","gt_boxes")]
    grid=[]; details={}
    for weight,wbits in WEIGHTS.items():
        dest=stage if weight in NEW else seven if weight=="seg" else six
        prefix=STORED.get(weight,weight)
        saved=summary_map[dest]["scores"][prefix]
        rr={}
        for s in SPLITS:
            file=dest/"output"/(prefix+"_"+s+".jsonl")
            rr[s]=[prepare_row(json.loads(line),masks) for line in file.read_bytes().splitlines()]
            require([r["id"] for r in rr[s]]==ids[s],f"{weight} {s} IDs")
            for r in rr[s]:
                require([r[k] for k in ("class_labels","small","gt_classes","gt_boxes")]==reference[r["id"]],r["id"]+" annotation")
        index={r["id"]:r for r in rr["dev"]+rr["hold"]}
        rr["all"]=[index[iid] for iid in order]
        details[weight]={}
        for s,rows in rr.items():
            parts=components(rows,detection_map);details[weight][s]=parts
            for name,bits in RECIPE.items():
                if name in saved[s]:
                    equal(get_score(parts,bits,len(rows)),saved[s][name],weight+" "+s+" "+name)
            for bits in itertools.product((0,1),repeat=4):
                rec=get_score(parts,bits,len(rows)); plant=rec["plant"]
                d=dict(split=s,n=len(rows),weight=weight,c5_weight=wbits[0],plant_bias=wbits[1],seg_bias=wbits[2],
                    plant_assist=bits[0],other_class_fusion=bits[1],det_rerank=bits[2],seg_fusion=bits[3],
                    inference="".join(map(str,bits)),evidence="fresh_cloud" if weight in NEW else "prior_cloud")
                d.update((m+"_100",rec[m]*100.) for m in METRICS)
                d.update(plant_tp=plant["tp"],plant_fp=plant["fp"],plant_fn=plant["fn"],
                    small_plant_tp=plant["small_tp"],small_plant_n=plant["small_n"])
                grid.append(d)
    require(len(grid)==384 and len({(r["split"],r["weight"],r["inference"]) for r in grid})==384,"full factorial grid")
    main=[r for r in grid if r["weight"] in ("original","plant","seg","combined") and r["inference"] in ("0000","1111")]
    write_csv(stage/"matrix_128.csv",grid)
    write_csv(stage/"main_8.csv",main)
    write_json(stage/"matrix_128.json",grid)
    write_json(stage/"component_metrics.json",details)
    return dict(cells_per_split=128,splits={**{s:len(ids[s]) for s in SPLITS},"all":len(order)},records=len(grid),
        fresh_checkpoint_states=list(NEW),history_checkpoint_states=list(STORED),fresh_forward_batches=len(expected),
        input_records_sha256=sources,source_sha256=proto["source_sha256"],summary_sha256=sha(stage/"output/summary.json"),
        prior_summary_sha256={k.name:sha(k/"output/summary.json") for k in (six,seven)},
        score_scale_csv="0 to 100",classes=proto.get("classes",ref["classes"]),matrix_sha256=sha(stage/"matrix_128.csv"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--project",type=Path,default=COURSE)
    args=parser.parse_args()
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="matrix8_",dir=args.destination.parent) as tmp:
        stage=Path(tmp)/"evidence"
        files={"run8.py","launch.sh","cloud.log","output/protocol.json","output/summary.json"}
        files.update("output/"+w+"_"+s+".jsonl" for w in NEW for s in SPLITS)
        with zipfile.ZipFile(args.archive) as z:
            require(set(z.namelist())==files and len(z.namelist())==len(files) and z.testzip() is None,"archive file names/CRC")
            z.extractall(stage)
        result=audit(args.project,stage)
        result["archive_sha256"]=sha(args.archive)
        write_json(stage/"verification.json",result)
        if Path(__file__).resolve()!=(stage/"audit8.py").resolve():
            shutil.copyfile(__file__,stage/"audit8.py")
        if args.destination.exists():
            for f in stage.rglob("*"):
                if f.is_file():
                    dest=args.destination/f.relative_to(stage)
                    require(dest.is_file() and sha(dest)==sha(f),"mismatch in existing result "+str(dest))
        else:
            stage.rename(args.destination)
    print(json.dumps({k:result[k] for k in ("cells_per_split","splits","fresh_forward_batches","matrix_sha256")},ensure_ascii=False))


if __name__=="__main__":
    main()
