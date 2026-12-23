"""Reproduce the two deployed policies on selected images for the comparison figures."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from run_combo3 import SHA256, decode_predictions, load_model, read_test_truth, test_image
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import box_iou


WORKSPACE = Path(__file__).resolve().parents[2]
SCRATCH = Path(__file__).resolve().parent
COURSE = Path(r"大作业")
DATA = COURSE / "VOCdataset"
WEIGHT = Path(r"大作业/最终交付.zip")
RECORDS = WORKSPACE / "outputs" / "combo3_ep27_重复框复评"
SELECTION = {
    "validation": {"2009_004455": "loss"},
    "test": {"2011_003066": "gain", "2011_003114": "gain", "2011_001714": "gain",
             "2010_005705": "loss", "2010_004763": "loss"},
}


def match_annotations(detections, truth):
    scores = detections["scores"]
    labels = detections["labels"]
    boxes = detections["boxes"]
    targets = truth["labels"]
    ordered = np.argsort(-scores, kind="stable")
    selected = ordered[scores[ordered] >= .50]
    overlaps = box_iou(boxes, truth["boxes"])
    overlaps[labels[:, None] != targets[None, :]] = -1
    annotations, used = [], set()
    for j in selected:
        nearest = int(overlaps[j].argmax()) if len(targets) else -1
        if nearest < 0 or overlaps[j, nearest] < .50:
            status, gi = "other", None
        elif nearest in used:
            status, gi = "duplicate", nearest
        else:
            status, gi = "hit", nearest
            used.add(nearest)
        annotations.append({"box": boxes[j].tolist(), "score": float(scores[j]), "class_id": int(labels[j]),
                            "status": status, "gt": gi})
    best = [float(scores[overlaps[:, i] >= .50].max()) if np.any(overlaps[:, i] >= .50) else None
            for i in range(len(targets))]
    return {"annotations": annotations, "hits": sorted(used),
            "tp": len(used), "fp": len(annotations) - len(used), "fn": len(targets) - len(used),
            "duplicates": sum(box["status"] == "duplicate" for box in annotations),
            "box_total": len(scores), "best_score_by_target": best}


def expects(split):
    with (RECORDS / f"{split}_per_image.csv").open(newline="", encoding="utf-8-sig") as file:
        return {(r["image_id"], r["recipe"]): tuple(int(r[key]) for key in ("tp_050", "fp_050", "fn_050", "duplicate_fp_050"))
                for r in csv.DictReader(file) if r["mode"] == "joint" and r["recipe"] in {"base", "hard050"}}


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    model, _ = load_model(WEIGHT, device)
    val_ids = split_ids(DATA)[1]
    test_ids = (DATA / "split_test.txt").read_text(encoding="utf-8-sig").split()
    val = VOCMultiTask(str(DATA), val_ids, train=False, with_original=True)
    test_truth = read_test_truth(COURSE / "VOC700训练集.zip", test_ids)[1]
    result = []
    for split, ids in (("validation", val_ids), ("test", test_ids)):
        selected = SELECTION[split]
        reference = expects(split)
        # Use the same batch grouping as the locked comparison so score ties are reproducible.
        for offset in sorted({ids.index(key) // 4 * 4 for key in selected}):
            batch_ids = ids[offset:offset+4]
            if split == "validation":
                items = [val[i] for i in range(offset, offset+len(batch_ids))]
                images = [row["image"] for row in items]
                geometry = [row["geometry"] for row in items]
                annotations = [{"boxes": row["original_boxes"].numpy(), "labels": row["original_labels"].numpy()}
                               for row in items]
            else:
                images, geometry = zip(*(test_image(DATA, key) for key in batch_ids), strict=True)
                annotations = test_truth[offset:offset+len(batch_ids)]
            outputs = model(torch.stack(images).to(device), geometry)
            predictions = {arm: decode_predictions(model, outputs, geometry, nms_iou=nms, box_mask_alpha=.50)["joint"]
                           for arm, nms in (("base", .60), ("hard050", .50))}
            for j, image_id in enumerate(batch_ids):
                if image_id not in selected:
                    continue
                truth = annotations[j]
                comparisons = {}
                for arm, batch in predictions.items():
                    evidence = match_annotations(batch[j], truth)
                    actual = tuple(evidence[k] for k in ("tp", "fp", "fn", "duplicates"))
                    assert actual == reference[image_id, arm], (image_id, arm, actual, reference[image_id, arm])
                    comparisons[arm] = evidence
                base, changed = (comparisons[k] for k in ("base", "hard050"))
                lost = sorted(set(base["hits"])-set(changed["hits"]))
                gained = sorted(set(changed["hits"])-set(base["hits"]))
                if selected[image_id] == "gain":
                    assert changed["duplicates"] < base["duplicates"] and changed["tp"] >= base["tp"]
                else:
                    assert lost and changed["tp"] < base["tp"]
                image_folder = "trainval/trainval_images" if split == "validation" else "test/test_images"
                result.append({"image_id": image_id, "split": split, "direction": selected[image_id],
                               "path": str(DATA / image_folder / f"{image_id}.jpg"),
                               "gt_boxes": truth["boxes"].tolist(), "gt_labels": truth["labels"].tolist(),
                               "comparisons": comparisons, "lost_targets": lost, "gained_targets": gained})
                answers = f"{base['tp']}→{changed['tp']} TP; {base['duplicates']}→{changed['duplicates']} duplicates"
                print(image_id, answers, "lost", lost, "new", gained, flush=True)
    (SCRATCH / "paired_examples.json").write_text(json.dumps({"sha256": SHA256, "examples": result},
                                                             ensure_ascii=False, allow_nan=False, indent=2),
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
