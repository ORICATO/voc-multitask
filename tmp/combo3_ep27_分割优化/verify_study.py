import csv
import json
import math
import sys
from pathlib import Path


root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
lock = json.loads((root / "locked_configurations.json").read_text(encoding="utf-8"))
assert summary["checkpoint_sha256"] == lock["checkpoint_sha256"]
assert summary["splits"] == {"train": 1258, "validation": 315, "test": 700}
assert summary["epochs_per_trained_recipe"] == lock["segmentation_training_epochs"] == 6
recipes = set(lock["recipes"])
assert len(recipes) == 8
metrics = ("macro_f1", "mAP50", "mIoU", "mean")
for group, expected in (("validation", 315), ("test", 700)):
    rows = summary[group]
    assert len(rows) == 2 * len(recipes)
    modes = {mode: {row["recipe"] for row in rows if row["mode"] == mode} for mode in ("native", "joint")}
    assert set(modes["native"]) == set(modes["joint"]) == recipes
    for row in rows:
        assert row["images"] == expected
        assert all(math.isfinite(row[k]) and 0 <= row[k] <= 1 for k in metrics)
        assert math.isclose(sum(row[k] for k in metrics[:3]) / 3, row["mean"], abs_tol=1e-12)
    for k in ("macro_f1", "mAP50"):
        assert len({row[k] for row in rows if row["mode"] == "native"}) == 1, (group, k)
        assert len({row[k] for row in rows if row["mode"] == "joint" and not row["recipe"].startswith("ce")}) == 1, (group, k)
    assert len({row["mIoU"] for row in rows if row["mode"] == "native" and not row["recipe"].startswith("ce")}) == 1
with (root / "training.csv").open(newline="", encoding="utf-8-sig") as file:
    training = list(csv.DictReader(file))
assert len(training) == 18
for arm in ("ce", "ce_lovasz", "ce_lovasz_crop"):
    rows = [row for row in training if row["recipe"] == arm]
    assert [int(r["epoch"]) for r in rows] == list(range(1, 7))
    assert (root / f"{arm}_head.pth").stat().st_size > 0
    assert all((int(row["crop_views"]) > 0) == arm.endswith("_crop") for row in rows)
    assert all((float(row["train_lovasz"]) > 0) == (arm != "ce") for row in rows)
with (root / "per_class.csv").open(newline="", encoding="utf-8-sig") as file:
    classes = list(csv.DictReader(file))
assert len(classes) == 21 * 8 * 2 * 4
for row in classes:
    total = sum(int(row[k]) for k in ("tp_pixels", "fp_pixels", "fn_pixels"))
    assert math.isclose(int(row["tp_pixels"]) / total if total else 0., float(row["IoU"]))
    if row["interior_fn"]:
        assert int(row["interior_fn"]) <= min(int(row["fn_pixels"]), int(row["interior_pixels"]))
print("Verified 8 configurations on 315 and 700, 18 training epochs, and all per-class pixel measurements.")
