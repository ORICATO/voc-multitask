import csv
import json
import sys
from pathlib import Path


root = Path(sys.argv[1])
assert (root / "results.json").is_file(), "No locked experiment result has been produced"
result = json.loads((root / "results.json").read_text(encoding="utf-8"))
groups = result["splits"]
assert groups["train"] == 1258 and groups["development"] == 157 and groups["verification"] == 158
assert groups["years"] == {"2008": 130, "2009": 111, "2010": 74}
assert result["baseline_identity"]
with (root / "comparison.csv").open(newline="", encoding="utf-8-sig") as src:
    rows = list(csv.DictReader(src))
assert all(any(r["recipe"] == recipe for r in rows) for recipe in ("base512", "base640", "seg_refine"))
with (root / "candidate_stages.csv").open(newline="", encoding="utf-8-sig") as src:
    rows = list(csv.DictReader(src))
assert len(rows) == 1352 and {row["canvas"] for row in rows} == {"512", "640"}
stages = ("raw_iou", "score_iou", "topk_iou", "nms_iou", "cap_iou")
assert all(all(float(row[a]) + 0.000001 >= float(row[b]) for a, b in zip(stages, stages[1:])) for row in rows)
assert (root / "year_strata.csv").is_file() and (root / "training.csv").is_file()
if result["promoted"]:
    assert (root / "test" / "scores.csv").is_file()
    for mode in ("native", "joint"):
        for task, count in (("classification", 20), ("detection", 700), ("segmentation", 700)):
            assert len(list((root / "test" / mode / "predictions" / task).iterdir())) == count
print("Experiment deliverables, candidate funnel, and selected test export verified.")
