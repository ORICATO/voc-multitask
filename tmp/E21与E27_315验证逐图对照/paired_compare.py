"""Compare the original E21 and E27 models on identical validation images."""
import json
import time
from collections import Counter

import numpy as np
import torch
from PIL import Image

from case_metrics import compare_flag, classification_case, detection_case, segmentation_case
from run_combo3 import evaluate
from seg_study import write_csv, write_json
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.overall_rules import apply_cls, apply_seg, prepare
from voc_kd_inputs.voc_heads import VOC_CLASSES


ROOT, COURSE = globals()["ROOT"], globals()["COURSE"]
MODELS, CHECKPOINTS = globals()["MODELS"], globals()["CHECKPOINTS"]
DATASET = COURSE / "VOCdataset"
OUT = ROOT / "outputs" / "E21与E27_315验证逐图对照"
MODES = ("native", "joint")
KEYS = ("classification", "detection", "segmentation", "all")
TASKS = {"classification": "分类", "detection": "检测", "segmentation": "分割", "all": "三任务均达标"}
MODENAMES = {"native": "原生", "joint": "联合"}
DIRECTIONS = {"E27_only": "第27轮达标_E21未达标", "E21_only": "E21达标_第27轮未达标",
              "both": "都达标", "neither": "均未达标"}
DEVICE = torch.device("cuda")


def cpu_record(item):
    return {key: item[key].cpu().numpy() for key in ("class_present", "boxes", "labels", "scores", "mask")}


@torch.inference_mode()
def infer(model, images, geometry):
    outputs = model(images, geometry)
    native = model.heads.predict(outputs, geometry, class_threshold=.50, score_threshold=.05, nms_iou=.60)
    joint = []
    for item, logits, geo in zip(native, outputs["segmentation"], geometry, strict=True):
        state = prepare(item, logits, geo)
        scores = item["scores"] * (.50 + .50 * (4 * state.support).clamp(max=1).sqrt())
        joint.append({**item, "class_present": apply_cls(state, "box_and_mask"),
                      "scores": scores, "mask": apply_seg(state, "image_and_box")})
    return {"native": [cpu_record(item) for item in native], "joint": [cpu_record(item) for item in joint]}


def score_case(prediction, truth):
    values = {"classification": classification_case(prediction["class_present"], truth["class_labels"]),
              "detection": detection_case(prediction, truth["detection"]),
              "segmentation": segmentation_case(prediction["mask"], truth["mask"])}
    values["all"] = {"pass": all(value["pass"] for value in values.values())}
    return values


def compare_case(result, truth):
    models = {name: score_case(result[name], truth) for name in ("E21", "E27")}
    directions = {task: compare_flag(models["E21"][task]["pass"], models["E27"][task]["pass"]) for task in KEYS}
    e21 = np.asarray(models["E21"]["detection"]["matched_targets"], dtype=bool)
    e27 = np.asarray(models["E27"]["detection"]["matched_targets"], dtype=bool)
    return {**models, "direction": directions, "targets_E27_only": np.flatnonzero(e27 & ~e21).tolist(),
            "targets_E21_only": np.flatnonzero(e21 & ~e27).tolist()}


def sheet_row(case, mode, task=None):
    r = case[mode]
    row = {"图像ID": case["image_id"], "原图路径": case["path"], "推理模式": MODENAMES[mode]}
    if task:
        row.update({"判定项": TASKS[task], "方向": DIRECTIONS[r["direction"][task]]})
    for label in ("E21", "E27"):
        cls, det, seg = (r[label][task] for task in KEYS[:3])
        row.update({f"{label}_分类漏判": " ".join(cls["missed"]), f"{label}_分类误报": " ".join(cls["extra"]),
                    f"{label}_检测TP": det["tp"], f"{label}_检测FP": det["fp"], f"{label}_检测FN": det["fn"],
                    f"{label}_漏检类别": " ".join(det["missing_classes"]),
                    f"{label}_检测误报类别": " ".join(det["extra_classes"]),
                    f"{label}_逐图前景mIoU": seg["foreground_iou"]})
    for task in KEYS:
        row[f"{TASKS[task]}_对照"] = DIRECTIONS[r["direction"][task]]
    for key in ("targets_E27_only", "targets_E21_only"):
        row[key] = " ".join(VOC_CLASSES[case["gt_boxes"][i]["class_id"] - 1] for i in r[key])
    return row


def select_examples(cases, direction):
    left = "E21" if direction == "E27_only" else "E27"
    right = "E27" if direction == "E27_only" else "E21"
    candidates = [i for i, row in enumerate(cases) if row["joint"]["direction"]["all"] == direction]
    if not candidates:
        candidates = [i for i, row in enumerate(cases) if direction in row["joint"]["direction"].values()]
    def priority(index):
        r = cases[index]["joint"]
        det_left, det_right = r[left]["detection"], r[right]["detection"]
        votes = sum(r["direction"][k] == direction for k in KEYS[:3])
        det_gain = det_left["fp"] + det_left["fn"] - det_right["fp"] - det_right["fn"]
        m = (r[right]["segmentation"]["foreground_iou"] or 0.) - (r[left]["segmentation"]["foreground_iou"] or 0.)
        return (votes, det_gain, m)
    candidates.sort(key=priority, reverse=True)
    picked = []
    for task in ("detection", "classification", "segmentation"):
        available = next((i for i in candidates if i not in picked
                          and cases[i]["joint"]["direction"][task] == direction), None)
        if available is not None:
            picked.append(available)
    for i in candidates:
        if i not in picked and len(picked) < 3:
            picked.append(i)
    return picked


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "summary.json").exists():
        raise FileExistsError("A completed paired comparison is already present")
    _, ids = split_ids(DATASET)
    canonical = (ROOT / "outputs" / "1057训练201开发_教师选模" / "inputs" / "course_validation_ids.txt").read_text(
        encoding="utf-8-sig",
    ).split()
    assert ids == canonical and len(set(ids)) == 315
    data = VOCMultiTask(str(DATASET), ids, train=False, canvas=512, with_original=True)
    predictions = {name: {mode: [] for mode in MODES} for name in ("E21", "E27")}
    gt_labels, gt_det, gt_masks, cases = [], [], [], []
    started = time.monotonic()
    for offset in range(0, len(ids), 4):
        samples = [data[i] for i in range(offset, min(offset+4, len(ids)))]
        images = torch.stack([row["image"] for row in samples]).to(DEVICE)
        geometry = [row["geometry"] for row in samples]
        batch = {name: infer(model, images, geometry) for name, model in MODELS.items()}
        for i, sample in enumerate(samples):
            image_id = sample["image_id"]
            gt = {"class_labels": sample["class_labels"].numpy(),
                  "detection": {"boxes": sample["original_boxes"].numpy(), "labels": sample["original_labels"].numpy()},
                  "mask": sample["original_mask"].numpy()}
            gt_labels.append(gt["class_labels"])
            gt_det.append(gt["detection"])
            gt_masks.append(gt["mask"])
            path = DATASET / "trainval" / "trainval_images" / f"{image_id}.jpg"
            r = {"image_id": image_id, "path": str(path),
                 "labels": [VOC_CLASSES[j] for j in np.flatnonzero(gt["class_labels"] == 1)],
                 "gt_boxes": [{"xyxy": box.tolist(), "class_id": int(label)}
                              for box, label in zip(gt["detection"]["boxes"], gt["detection"]["labels"], strict=True)]}
            for mode in MODES:
                paired = {name: batch[name][mode][i] for name in MODELS}
                r[mode] = compare_case(paired, gt)
                for name, value in paired.items():
                    predictions[name][mode].append(value)
            cases.append(r)
        done = offset + len(samples)
        if done == len(ids) or (offset//4 + 1) % 16 == 0:
            print(f"Paired native/joint predictions: {done}/{len(ids)} ({time.monotonic()-started:.1f}s)", flush=True)

    metrics = {name: evaluate(pred, (gt_labels, gt_det, gt_masks)) for name, pred in predictions.items()}
    # Verify the original baseline and the current E27 configuration at normal inference entry points.
    recent = json.loads((ROOT / "outputs" / "combo3_ep27_分割优化" / "summary.json").read_text(encoding="utf-8"))["validation"]
    expected = {r["mode"]: r for r in recent if r["recipe"] == "ep27"}
    for mode in MODES:
        assert all(abs(metrics["E27"][mode][key] - expected[mode][key]) < .001 for key in ("macro_f1", "mAP50", "mIoU", "mean"))
    assert abs(metrics["E21"]["native"]["mean"] - .8286) < .0015
    print("Both checkpoint metrics reproduced their saved validation references.", flush=True)

    counts = {mode: {task: dict(Counter(case[mode]["direction"][task] for case in cases)) for task in KEYS}
              for mode in MODES}
    all_rows = [sheet_row(case, mode) for mode in MODES for case in cases]
    write_csv(OUT / "315张逐图指标与判定.csv", all_rows)
    for direction in ("E27_only", "E21_only"):
        rows = [sheet_row(case, mode, task) for mode in ("joint", "native") for task in ("all", *KEYS[:3])
                for case in cases if case[mode]["direction"][task] == direction]
        write_csv(OUT / f"{DIRECTIONS[direction]}.csv", rows)
    example_rows = {}
    for direction in ("E27_only", "E21_only"):
        picked = select_examples(cases, direction)
        example_rows[direction] = [cases[i]["image_id"] for i in picked]
        for i in picked:
            folder = OUT / "示例掩膜" / cases[i]["image_id"]
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(gt_masks[i]).save(folder / "GT.png")
            for name in MODELS:
                Image.fromarray(predictions[name]["joint"][i]["mask"]).save(folder / f"{name}.png")
    task_hits = {
        mode: {direction: sum(bool(case[mode][direction]) for case in cases)
               for direction in ("targets_E27_only", "targets_E21_only")}
        for mode in MODES
    }
    write_json(OUT / "cases.json", cases)
    write_json(OUT / "summary.json", {"images": len(ids), "checkpoint_sha256": CHECKPOINTS, "score_threshold": .50,
                                     "detection_iou": .50, "segmentation_foreground_mIoU_reference": .50,
                                     "joint_detection_mask_alpha": .50, "counts": counts, "metrics": metrics,
                                     "examples_joint": example_rows, "detection_changed_target_image_counts": task_hits})
    print(f"Complete paired results saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
