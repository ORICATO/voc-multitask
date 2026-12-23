import csv
import json
import math
import sys
from pathlib import Path

import torch

from variants import P2DetectionHead
from voc_kd_inputs.voc_heads.detection import DetectionHead


root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
lock = json.loads((root / "locked_configurations.json").read_text(encoding="utf-8"))
assert summary["checkpoint_sha256"] == lock["starting_checkpoint_sha256"]
assert summary["splits"] == {"train": 1258, "validation": 315, "test": 700}
assert summary["epochs_per_trained_recipe"] == lock["epochs"] == 6
assert summary["optimizer_steps_per_trained_recipe"] == lock["optimizer_steps"] == 948
assert lock["canvas"] == 512 and lock["joint_mask_score_alpha"] == .50

recipes = set(lock["measured_recipes"])
metrics = ("macro_f1", "mAP50", "mIoU", "mean")
for group, expected in (("validation", 315), ("test", 700)):
    rows = summary[group]
    assert len(rows) == 2 * len(recipes) == 6
    for mode in ("native", "joint"):
        assert {row["recipe"] for row in rows if row["mode"] == mode} == recipes
    for row in rows:
        assert row["images"] == expected
        assert all(math.isfinite(row[k]) and 0 <= row[k] <= 1 for k in (*metrics, "mAP75"))
        assert math.isclose(sum(row[k] for k in metrics[:3]) / 3, row["mean"], abs_tol=1e-12)
    for k in ("macro_f1", "mIoU"):
        assert len({row[k] for row in rows if row["mode"] == "native"}) == 1, (group, k)

with (root / "training.csv").open(newline="", encoding="utf-8-sig") as file:
    training = list(csv.DictReader(file))
assert len(training) == 12
for i in range(1, 7):
    pair = [r for r in training if int(r["epoch"]) == i]
    assert {r["recipe"] for r in pair} == set(lock["training_arms"])
    for k in ("order_sha256", "physical_batch", "effective_batch", "optimizer_steps", "train_images"):
        assert len({r[k] for r in pair}) == 1
    assert int(pair[0]["optimizer_steps"]) == 158
    assert int(pair[0]["train_images"]) == 1258
for arm in lock["training_arms"]:
    state = torch.load(root / f"{arm}_head.pth", map_location="cpu", weights_only=True)
    assert state["recipe"] == arm and state["extra_epochs"] == 6
    assert state["starting_sha256"] == summary["checkpoint_sha256"]
    head = DetectionHead()
    if arm == "p2_ft":
        head = P2DetectionHead(head)
    head.load_state_dict(state["head"], strict=True)

for dataset, count in (("validation", 676), ("test", 1805)):
    with (root / f"{dataset}_candidate_stages.csv").open(newline="", encoding="utf-8-sig") as file:
        traces = list(csv.DictReader(file))
    for recipe in recipes:
        assert len([r for r in traces if r["recipe"] == recipe]) == count
    stage = ("raw_iou", "score_iou", "topk_iou", "nms_iou", "cap_iou")
    for row in traces:
        assert all(float(row[a]) + 0.000001 >= float(row[b]) for a, b in zip(stage, stage[1:]))
    for recipe in recipes:
        subset = [r for r in traces if r["recipe"] == recipe]
        assert sum(int(r["joint_match"]) for r in subset) <= sum(float(r["cap_iou"]) >= .50 for r in subset)
print("Verified 315+700 scores, both 948-step checkpoints, frozen-task invariance, and all target traces.")
