import csv
import json
import math
import sys
from pathlib import Path

from PIL import Image


root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
recipes = set(summary["configuration"]["configs"])
assert len(recipes) == 6 and summary["configuration"]["cap"] == 100
with (root/"comparison.csv").open(newline="",encoding="utf-8-sig") as file:
    assert len(list(csv.DictReader(file))) == 48
for split, count in (("validation",315),("test",700)):
    scores = summary[split]
    with (root/f"{split}_per_image.csv").open(newline="",encoding="utf-8-sig") as file:
        image_rows = list(csv.DictReader(file))
    assert len(scores) == 12 and len(image_rows) == count * 12
    keyed = {(r["recipe"],r["mode"],r["image_id"]) for r in image_rows}
    assert len(keyed) == len(image_rows)
    for mode in ("native","joint"):
        assert {r["recipe"] for r in scores if r["mode"] == mode} == recipes
    for row in scores:
        related = [r for r in image_rows if r["recipe"]==row["recipe"] and r["mode"]==row["mode"]]
        assert len(related) == row["images"] == count
        assert all(0 <= int(r["duplicate_fp_050"]) <= int(r["fp_050"]) <= int(r["boxes_050"]) <= int(r["boxes"]) <= 100 for r in related)
        assert sum(int(r["duplicate_fp_050"]) for r in related) == row["duplicate_fp_050"]
        keys = ("macro_f1","mAP50","mIoU")
        assert all(math.isfinite(row[k]) and 0 <= row[k] <= 1 for k in (*keys,"mAP75"))
        assert math.isclose(sum(row[k] for k in keys)/3,row["mean"],abs_tol=1.e-12)
    original = next(row for row in scores if row["mode"]=="native" and row["recipe"]=="base")
    for row in (r for r in scores if r["mode"]=="native" and r["recipe"] in {"post055","rank_hard060","rank_soft060"}):
        assert all(row[k]==original[k] for k in ("macro_f1","mAP50","mAP75","mIoU","mean","duplicate_fp_050"))
    joint = {r["recipe"]:r for r in scores if r["mode"]=="joint"}
    assert joint["base"]["macro_f1"]==joint["post055"]["macro_f1"]
    assert joint["base"]["mIoU"]==joint["post055"]["mIoU"]
with Image.open(root/"去重前后对照.png") as image:
    image.verify()
print("Verified six variants on 315+700, both modes, per-image counts, scores and plotted examples.")
