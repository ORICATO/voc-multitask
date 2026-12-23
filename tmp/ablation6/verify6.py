"""Audit a six-cell ablation archive against the course data and prior cloud records."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "overall5"))
from verify5 import COURSE, DATA, PREV, SPLIT, equal, load, load_rows, require, score, sha

PREVIOUS = COURSE / "三任务综合优化_单次前向"
ORIGINAL = COURSE / "第21轮 Cloud Studio 验证"
RECIPES = {
    "native": {"cls": "native", "det": "identity", "seg": "identity"},
    "plant_assist": {"cls": "identity", "det": "identity", "seg": "identity"},
    "joint": {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"},
}
WEIGHTS = ("original", "edited")
SPLITS = ("dev", "hold")
METRICS = ("macro_f1", "mAP50", "mIoU", "mean")
ROWS = {f"{weight}_{split}.jsonl" for weight in WEIGHTS for split in SPLITS}
ARTIFACTS = {"output/"+s for s in ROWS | {"protocol.json","summary.json"}}
FILES = ARTIFACTS | {"ablation6.py","cloud.log","launch.sh"}


def stream_digest(member):
    h = hashlib.sha256()
    for chunk in iter(lambda: member.read(2**20), b""):
        h.update(chunk)
    return h.hexdigest()


def read_masks(ids):
    counts = {}
    for iid in ids:
        with Image.open(DATA / "trainval/trainval_segmentations" / (iid + ".png")) as im:
            values = np.asarray(im).ravel()
        counts[iid] = np.bincount(values[values != 255], minlength=21).tolist()
    return counts


def validate_decisions(row):
    probs = np.asarray(row["class_probabilities"])
    require(probs.shape == (20,) and np.all((0 <= probs) & (probs <= 1)), "probabilities")
    native = probs >= .5
    require(row["cls"]["native"] == native.tolist(), "native classification "+row["id"])
    by_class = np.zeros(20)
    np.maximum.at(by_class, np.asarray(row["box_classes"], dtype=int)-1, row["det"]["identity"])
    assisted = native.copy()
    assisted[15] |= by_class[15] >= .5
    require(row["cls"]["identity"] == assisted.tolist(), "plant-assisted classification")
    selected = np.asarray(row["cls"]["box_and_mask"])
    require(selected[15] == assisted[15] and not np.any(assisted & ~selected), "joint classification")
    require(np.all(~(selected & ~assisted) | (by_class >= .4)), "joint decision requires box")
    high = by_class >= .75
    high[15] = False
    require(np.all(selected[high]), "high confidence box decision")
    old, new = (np.asarray(row["det"][k]) for k in ("identity", "box_mask"))
    require(np.all((new >= old*.65-2e-7) & (new <= old+2e-7)), "box score calibration range")


def delta(a, b):
    return {k:float(a[k]-b[k]) for k in METRICS}


def pair_effect(rows_a, rows_b, key):
    changed = {"small_plant_gained":[], "small_plant_lost":[], "plant_fp_added":[], "plant_fp_removed":[]}
    cls_key = RECIPES[key]["cls"]
    for a,b in zip(rows_a, rows_b, strict=True):
        require(a["id"] == b["id"], "paired ids")
        old, new = a["cls"][cls_key][15], b["cls"][cls_key][15]
        if old != new:
            if a["small"]:
                changed["small_plant_gained" if new else "small_plant_lost"].append(a["id"])
            if a["class_labels"][15] == -1:
                changed["plant_fp_added" if new else "plant_fp_removed"].append(a["id"])
    return changed


def audit(stage):
    out = stage / "output"
    proto, summary = load(out/"protocol.json"),load(out/"summary.json")
    prev, lock = load(PREVIOUS/"output/summary.json"),load(PREVIOUS/"output/selection.json")
    require(proto["recipes"] == RECIPES and lock["selected"] == RECIPES["joint"], "recipes")
    require(proto["selection_sha256"] == sha(PREVIOUS/"output/selection.json") == prev["selection_sha256"], "frozen selection hash")
    official = (ORIGINAL/"val_ids.txt").read_text(encoding="utf-8-sig").split()
    ids = {s:proto[s+"_ids"] for s in SPLITS}
    split_ref = load(SPLIT)
    require(all(ids[s] == split_ref[s] for s in SPLITS) and proto["split_sha256"] == sha(SPLIT), "fixed partition")
    require((len(ids["dev"]),len(ids["hold"]),len(set(ids["dev"]+ids["hold"]))) == (157,158,315), "no repeated IDs")
    require(official == summary["official_order"] == prev["official_order"] and set(official) == set(ids["dev"]+ids["hold"]), "official order")
    require(set(summary["artifacts"]) == ROWS | {"protocol.json"}, "manifest names")
    for name,digest in summary["artifacts"].items():
        require(sha(out/name) == digest, "manifest "+name)
    sources = {"ablation6.py":stage/"ablation6.py","overall5.py":PREVIOUS/"overall5.py","overall_rules.py":PREVIOUS/"overall_rules.py"}
    for n,file in sources.items():
        require(proto["sources"][n] == sha(file), "source hash "+n)
    require(sha(stage/"ablation6.py") == sha(HERE/"ablation6.py"), "local cloud code agreement")
    with zipfile.ZipFile(COURSE/"weights.zip") as z, z.open("weights/best_epoch21_model.pth") as member:
        require(stream_digest(member) == proto["checkpoints"]["original"]["sha256"] == "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f", "source epoch21")
    require(sha(PREV/"extra_edited.pt") == proto["checkpoints"]["edited"]["sha256"] == prev["checkpoint_sha256"], "edited checkpoint")
    require(summary["protocol_sha256"] == sha(out/"protocol.json"),"protocol checksum")
    require(proto["historical_summary_sha256"] == sha(PREVIOUS/"output/summary.json"),"previous results checksum")
    require(datetime.fromisoformat(lock["sealed_utc"]) < datetime.fromisoformat(proto["started_utc"]) <= datetime.fromisoformat(summary["finished_utc"]), "historical lock timing")
    require(summary["settings"] == load(ORIGINAL/"metrics.json")["settings"],"checkpoint inference settings")
    lines=(stage/"cloud.log").read_text(encoding="utf-8").splitlines()
    forwards=[line for line in lines if line.startswith("FORWARD ")]
    expected=[]
    for weight in WEIGHTS:
        for split in SPLITS:
            tag=f"{weight}_{split}"
            sizes=summary["forward_batch_sizes"][tag]
            expected.extend(f"FORWARD {tag} {i} {n}" for i,n in enumerate(np.cumsum(sizes),1))
    require(expected == forwards and len(forwards)==80 and any(line.startswith("ABLATION6_DONE ") for line in lines),"completion and all 80 forward calls")
    hist = read_masks(official)
    metrics, paired, rows_by_weight = {},{},{}
    for weight in WEIGHTS:
        partitions = {}
        for tag in SPLITS:
            rows = load_rows(out/f"{weight}_{tag}.jsonl")
            require([r["id"] for r in rows] == ids[tag], weight+" "+tag+" IDs")
            expected_batches=[min(len(rows)-i,8) for i in range(0,len(rows),8)]
            require(summary["forward_batch_sizes"][weight+"_"+tag] == expected_batches,"forward sizes")
            prior = load_rows(PREVIOUS/"output"/(tag+".jsonl"))
            for r, old in zip(rows,prior,strict=True):
                validate_decisions(r)
                for k in ("id","class_labels","small","gt_classes","gt_boxes"):
                    require(r[k] == old[k], weight+" annotation "+k)
                if weight=="edited":
                    for k in ("boxes","box_classes","class_probabilities","det","seg"):
                        require(r[k]==old[k], "previous edited prediction "+k)
                    for key in ("identity", "box_and_mask"):
                        require(r["cls"][key]==old["cls"][key], "previous edited decision "+key)
                r["_mask_hist"] = hist[r["id"]]
            partitions[tag]=rows
        indexed={r["id"]:r for r in partitions["dev"]+partitions["hold"]}
        partitions["all"]=[indexed[i] for i in official]
        rows_by_weight[weight]=partitions
        metrics[weight]={}
        for tag,rows in partitions.items():
            metrics[weight][tag]={}
            for mode,recipe in RECIPES.items():
                current=score(rows,recipe)
                equal(current,summary["scores"][weight][tag][mode],f"{weight} {tag} {mode}")
                if weight=="edited" and mode!="native":
                    historic_mode={"plant_assist":"incumbent","joint":"selected"}[mode]
                    equal(current,prev["scores"][tag][historic_mode],f"prior {tag} {mode}")
                metrics[weight][tag][mode]={k:current[k] for k in METRICS+("plant",)}
    base=load(ORIGINAL/"metrics.json")
    base_metrics={"macro_f1":base["f1"],**{k:base[k] for k in METRICS[1:]}}
    historical_delta=delta(metrics["original"]["all"]["native"],base_metrics)
    # A previous original checkpoint evaluation used a different batch composition.
    # Record every difference; significance of any remaining delta is assessed separately.
    effects={}
    for tag in (*SPLITS,"all"):
        orig,edit=(metrics[w][tag] for w in WEIGHTS)
        gains={k:delta(edit[k],orig[k]) for k in RECIPES}
        effects[tag]={"edited_minus_original":gains,
                      "joint_minus_native":{w:delta(metrics[w][tag]["joint"],metrics[w][tag]["native"]) for w in WEIGHTS},
                      "joint_minus_plant_assist":{w:delta(metrics[w][tag]["joint"],metrics[w][tag]["plant_assist"]) for w in WEIGHTS},
                      "interaction_native":delta(gains["joint"],gains["native"]),
                      "interaction_plant_assist":delta(gains["joint"],gains["plant_assist"])}
        cloud_effects = summary["effects"][tag]
        for local_field,cloud_field in (("edited_minus_original","weight_effect_by_mode"),("joint_minus_native","joint_minus_native_by_weight"),("interaction_native","interaction_joint_vs_native"),("interaction_plant_assist","interaction_joint_vs_plant_assist")):
            equal(effects[tag][local_field],cloud_effects[cloud_field],tag+" "+local_field)
        paired[tag]={mode:pair_effect(rows_by_weight["original"][tag],rows_by_weight["edited"][tag],mode) for mode in RECIPES}
    equal(historical_delta,summary["reproduction"]["original_native_all_minus_historical"],"historical differences")
    return {"verification":"all six cells recomputed for development, held and official-order full sets",
            "previous_edited_reproduced":True,"previous_native_difference":historical_delta,
            "previous_native_matches_2e-6":max(abs(v) for v in historical_delta.values())<=2e-6,
            "original_metric_reference":base_metrics,"metrics":metrics,"effects_raw_metric":effects,"plant_image_changes":paired,
            "source_hashes":proto["sources"],"summary_sha256":sha(out/"summary.json")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("destination",type=Path)
    ns=parser.parse_args()
    ns.destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ablation6_verified_",dir=ns.destination.parent) as tmp:
        stage=Path(tmp)/"payload"
        with zipfile.ZipFile(ns.archive) as z:
            require(set(z.namelist())==FILES and len(z.namelist())==len(FILES) and z.testzip() is None,"archive manifest and CRC")
            z.extractall(stage)
        result=audit(stage)
        result["archive_sha256"]=sha(ns.archive)
        (stage/"verification.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        if ns.destination.exists():
            for f in stage.rglob("*"):
                if f.is_file():
                    dest=ns.destination/f.relative_to(stage)
                    require(dest.is_file() and sha(dest)==sha(f),"different existing destination "+str(dest))
        else:
            stage.rename(ns.destination)
        emit={"destination":str(ns.destination),"old_original_delta":result["previous_native_difference"],
              "all":result["effects_raw_metric"]["all"], "hold":result["effects_raw_metric"]["hold"]}
        print(json.dumps(emit, ensure_ascii=False, indent=2))

if __name__=="__main__":
    main()
