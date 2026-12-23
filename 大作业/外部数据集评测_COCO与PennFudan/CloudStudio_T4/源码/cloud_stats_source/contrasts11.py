"""Describe paired classification decisions and foreground class changes on the scored images."""
import argparse
import csv
import json
from pathlib import Path


CASES = ("original_native", "original_joint", "edited_native", "edited_joint")
METRICS = ("macro_f1_component", "AP50", "semantic_IoU")


def describe(folder):
    with (folder / "per_class.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    by_case = {case: {r["category"]: r for r in rows if r["case"] == case} for case in CASES}
    classes = list(by_case[CASES[0]])
    assert len(classes) == 20
    kept = set(json.loads((folder / "scores.json").read_bytes())["image_ids"])
    totals = {case: dict(tp=0, fp=0, fn=0, target_free_images_with_fp=0, target_free_fp=0) for case in CASES}
    seen = set()
    with (folder / "predictions.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["id"] not in kept:
                continue
            assert row["id"] not in seen
            seen.add(row["id"])
            y = row["class_labels"]
            for case, stats in totals.items():
                state, mode = case.split("_", 1)
                pairs = list(zip(y, row[state][mode]["cls"], strict=True))
                tp = sum(actual == 1 and pred for actual, pred in pairs)
                fp = sum(actual == -1 and pred for actual, pred in pairs)
                fn = sum(actual == 1 and not pred for actual, pred in pairs)
                stats["tp"] += tp
                stats["fp"] += fp
                stats["fn"] += fn
                if 1 not in y:
                    stats["target_free_images_with_fp"] += int(fp > 0)
                    stats["target_free_fp"] += fp
    assert seen == kept
    comparisons = {}
    deltas = []
    for base in ("original_native", "original_joint"):
        counts = {}
        for metric in METRICS:
            differences = {name: float(by_case["edited_joint"][name][metric]) - float(by_case[base][name][metric]) for name in classes}
            ordered = sorted(classes, key=differences.get)
            counts[metric] = dict(improved=sum(v > 1e-8 for v in differences.values()),
                                  tied=sum(abs(v) <= 1e-8 for v in differences.values()),
                                  declined=sum(v < -1e-8 for v in differences.values()),
                                  top=[(name, differences[name]) for name in ordered[-3:][::-1]],
                                  bottom=[(name, differences[name]) for name in ordered[:3]])
            for name in classes:
                deltas.append(dict(reference=base, configuration="edited_joint", metric=metric,
                                   category=name, delta_points=differences[name]))
        comparisons[base] = counts
    with (folder / "class_deltas.csv").open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=deltas[0])
        writer.writeheader()
        writer.writerows(deltas)
    (folder / "diagnostics.json").write_text(json.dumps(dict(classification=totals, foreground_class_comparisons=comparisons),
                                                       indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    describe(cli.parse_args().folder)
