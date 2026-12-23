"""Reproduce the shortlist using only the archived candidate definitions and validation table."""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "combo3_ep27_验证集优化"


def choose(rows):
    eligible = {}
    for row in rows:
        if row["group"] != "all" or row["mode"] != "joint" or int(row["images"]) != 315:
            continue
        values = {key:float(row[key]) for key in ("macro_f1","mAP50","mIoU","mean")}
        expected = sum(values[k] for k in ("macro_f1","mAP50","mIoU")) / 3
        name = row["recipe"]
        if name in eligible or not all(0 <= v <= 1 for v in values.values()) or not math.isclose(
                values["mean"],expected,rel_tol=0,abs_tol=1.e-10):
            raise ValueError(f"Invalid row or duplicate recipe: {name}")
        eligible[name] = values
    leader = max(eligible,key=lambda k:eligible[k]["mean"])
    seg = max(eligible,key=lambda k:eligible[k]["mIoU"])
    cls = max(eligible,key=lambda k:eligible[k]["macro_f1"])
    selected = {}
    for key, reason in ((leader,"验证综合分最高"),(seg,"验证分割 mIoU 最高"),(cls,"验证分类 Macro-F1 最高"),
                        ("shared_512","原输入尺度，全类别共用参数，不依赖额外树模型")):
        if eligible[key]["mean"] > eligible["hard050"]["mean"]:
            selected.setdefault(key,[]).append(reason)
    return selected


def freeze():
    source = HERE if (HERE / "finalist_validation.csv").exists() else SOURCE
    with (source / "finalist_validation.csv").open("r",encoding="utf-8-sig",newline="") as src:
        rows = list(csv.DictReader(src))
    choices = choose(rows)
    definitions = json.loads((source/"finalists.json").read_text(encoding="utf-8"))
    plans = {name:definitions[name] for name in choices}
    original = (source/"selected.json").read_bytes()
    prior = json.loads(original)
    if hashlib.sha256(original).hexdigest() != "9974cb297083df6fd0dca32c28a9ee1b172fcef913a3277bc3e22ae4528843ed":
        raise ValueError("Archived pre-test lock changed")
    if prior["plans"] != plans or prior["reasons"] != choices:
        raise ValueError("Validation-only reconstruction differs from the archived pre-test choices")
    for k,digest in prior["auxiliary_sha256"].items():
        src=source/f"box_{k}.txt"
        if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
            raise ValueError("Calibration parameters changed")
        if source != HERE:
            shutil.copyfile(src,HERE/src.name)
    if source != HERE:
        for name in ("selected.json","finalist_validation.csv","finalists.json","finalist_per_class.csv"):
            shutil.copyfile(source/name,HERE/name)
    print("Reconstructed from the 315 validation rows. Prior lock matched exactly:",choices)


if __name__=="__main__":
    freeze()
