"""Re-evaluate the exported epoch-21 VOC multitask model and record image-level errors."""
import argparse
import csv
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def match_boxes(pred, truth, box_iou):
    """Image-local form of metrics.detection_map, including its duplicate handling."""
    used = set()
    matches = {}
    for i in sorted(range(len(pred["scores"])), key=lambda j: -float(pred["scores"][j])):
        candidates = np.flatnonzero(truth["labels"] == pred["labels"][i])
        if not len(candidates):
            continue
        overlaps = box_iou(pred["boxes"][i:i + 1], truth["boxes"][candidates])[0]
        best = int(np.argmax(overlaps))
        j = int(candidates[best])
        if overlaps[best] >= 0.5 and j not in used:
            matches[i] = j
            used.add(j)
    return matches, [j for j in range(len(truth["labels"])) if j not in used]


def pack_boxes(obj, names):
    boxes = []
    for idx, (box, label) in enumerate(zip(obj["boxes"], obj["labels"])):
        record = {"class": names[int(label) - 1], "xyxy": box.tolist()}
        if "scores" in obj:
            record["score"] = float(obj["scores"][idx])
        boxes.append(record)
    return boxes


def describe_image(image_id, names, prob, labels, pred, gt, matrix, box_iou, threshold):
    detected, missed = match_boxes(pred, gt, box_iou)
    predicted_boxes = pack_boxes(pred, names)
    for i, box in enumerate(predicted_boxes):
        box["matched_gt_index"] = detected.get(i)
    intersection = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    foreground_iou = {
        name: float(intersection[c] / union[c])
        for c, name in enumerate(names, 1) if matrix[c].sum() > 0
    }
    return {
        "image_id": image_id,
        "image": f"trainval/trainval_images/{image_id}.jpg",
        "mask_prediction": f"predicted_masks/{image_id}.png",
        "classification": {
            "probabilities": dict(zip(names, prob.tolist())),
            "positive": [n for n, y in zip(names, labels) if y == 1],
            "ignored": [n for n, y in zip(names, labels) if y == 0],
            "missed": [n for n, y, p in zip(names, labels, prob) if y == 1 and p < threshold],
            "false_positive": [n for n, y, p in zip(names, labels, prob) if y < 0 and p >= threshold],
        },
        "detection": {"ground_truth": pack_boxes(gt, names), "predictions": predicted_boxes,
                      "missed_gt_indices": missed},
        "segmentation_iou_ground_truth_foreground": foreground_iou,
    }


def plant_misses(row):
    det = row["detection"]
    return sum(det["ground_truth"][i]["class"] == "pottedplant" for i in det["missed_gt_indices"])


def export_examples(rows, data, out):
    cases = []
    plant_cases = sorted((r for r in rows if plant_misses(r)), key=lambda r: (-plant_misses(r), r["image_id"]))
    chair_cases = sorted((r for r in rows if "chair" in r["segmentation_iou_ground_truth_foreground"]),
                        key=lambda r: (r["segmentation_iou_ground_truth_foreground"]["chair"], r["image_id"]))
    case_dir = out / "examples"
    case_dir.mkdir(exist_ok=True)
    for kind, group in [("pottedplant_detection", plant_cases[:5]), ("chair_segmentation", chair_cases[:5])]:
        for idx, row in enumerate(group, 1):
            image_id = row["image_id"]
            original = Image.open(data / row["image"]).convert("RGB")
            panels = [original, original.copy(), original.copy()]
            if kind == "pottedplant_detection":
                det = row["detection"]
                titles = ["Original", "GT pottedplant: red=miss, green=matched",
                          "Pred pottedplant: red=FP, green=matched"]
                for panel, boxes in [(1, det["ground_truth"]), (2, det["predictions"])]:
                    draw = ImageDraw.Draw(panels[panel])
                    for j, box in enumerate(boxes):
                        if box["class"] != "pottedplant":
                            continue
                        error = j in det["missed_gt_indices"] if panel == 1 else box["matched_gt_index"] is None
                        color = "#ff4848" if error else "#34d278"
                        draw.rectangle(box["xyxy"], outline=color, width=3)
                        if panel == 2:
                            draw.text(tuple(box["xyxy"][:2]), f'{box["score"]:.2f}', fill="white", stroke_width=1, stroke_fill="black")
                detail = {"missed_pottedplant_instances": plant_misses(row)}
            else:
                gt = np.array(Image.open(data / "trainval/trainval_segmentations" / f"{image_id}.png"))
                pred = np.array(Image.open(out / row["mask_prediction"]))
                titles = ["Original", "GT chair (yellow)", "Pred chair (yellow), ignoring void"]
                for panel, mask in [(1, gt), (2, pred)]:
                    binary = (mask == 9) & (gt != 255)
                    arr = np.array(original)
                    arr[binary] = 0.35 * arr[binary] + 0.65 * np.array([255, 215, 0])
                    panels[panel] = Image.fromarray(arr)
                detail = {"chair_iou": row["segmentation_iou_ground_truth_foreground"]["chair"]}
            width, height = original.size
            slot = max(width, 300)
            canvas = Image.new("RGB", (3 * slot, height + 40), "#20252a")
            draw = ImageDraw.Draw(canvas)
            for col, (title, panel) in enumerate(zip(titles, panels)):
                draw.text((col * slot + 4, 3), title, fill="white")
                canvas.paste(panel, (slot * col, 20))
            draw.text((4, height + 23), image_id, fill="white")
            name = f"examples/{kind}_{idx:02d}_{image_id}.jpg"
            canvas.save(out / name, quality=91)
            cases.append({"image_id": image_id, "task": kind, "comparison": name, **detail})
    (out / "examples.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "weights", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    args = parser.parse_args()
    sys.path[:0] = [str(args.code.resolve()), str((args.code / "vendor").resolve())]
    import torch
    import timm
    from torch.utils.data import DataLoader
    from backbone import build_backbone
    from data import VOCMultiTask, collate, split_ids
    from metrics import box_iou, confusion_matrix, detection_map, macro_f1, mean_iou
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads, VOC_CLASSES

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    if ckpt.get("epoch") != 20:
        raise ValueError(f'Expected epoch 20 (zero-based), got {ckpt.get("epoch")!r}')
    cfg = ckpt["args"]
    reference = ckpt.get("metrics", {})
    train_ids, ids = split_ids(args.data, cfg["seed"], cfg["train_ratio"])
    if len(train_ids) != 1258 or len(ids) != 315 or len(set(train_ids + ids)) != 1573:
        raise ValueError("Unexpected baseline split")
    ds = VOCMultiTask(args.data, ids, train=False, canvas=cfg["canvas"], with_original=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU instance or explicitly pass --device cpu.")
    native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    use_bf16 = args.precision == "bf16" or (args.precision == "auto" and native_bf16)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model.to(device).eval()
    args.out.mkdir(exist_ok=True, parents=True)
    mask_dir = args.out / "predicted_masks"
    mask_dir.mkdir(exist_ok=True)
    names = list(VOC_CLASSES)
    probabilities, labels, predictions, truths, masks, true_masks, rows = [], [], [], [], [], [], []
    cls_threshold = cfg["class_threshold"]
    print(f"epoch=21 device={device} precision={'bf16' if use_bf16 else 'fp32'} val={len(ids)}", flush=True)
    with torch.inference_mode():
        for images, targets, geometry, batch in loader:
            with torch.autocast(device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext():
                outputs = model(images.to(device, non_blocking=True), geometry)
            results = model.heads.predict(outputs, geometry, class_threshold=cls_threshold,
                                         score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
            for item, target, meta in zip(results, targets, batch):
                iid = meta["image_id"]
                prob = item["class_probabilities"].float().cpu().numpy()
                lab = target["class_labels"].numpy()
                pred = {key: item[key].float().cpu().numpy() for key in ("boxes", "scores")}
                pred["labels"] = item["labels"].cpu().numpy()
                gt = {key: meta["original_" + key].numpy() for key in ("boxes", "labels")}
                mask, original = item["mask"].cpu().numpy(), meta["original_mask"].numpy()
                probabilities.append(prob)
                labels.append(lab)
                predictions.append(pred)
                truths.append(gt)
                masks.append(mask)
                true_masks.append(original)
                matrix = confusion_matrix([mask], [original])
                rows.append(describe_image(iid, names, prob, lab, pred, gt, matrix, box_iou, cls_threshold))
                Image.fromarray(mask).save(mask_dir / f"{iid}.png")
            if len(rows) % 40 < len(batch) or len(rows) == len(ids):
                print(f"validated {len(rows)}/{len(ids)}", flush=True)
    if [row["image_id"] for row in rows] != ids:
        raise RuntimeError("The evaluated IDs differ from the original split")
    probabilities, labels = np.stack(probabilities), np.stack(labels)
    f1 = macro_f1(probabilities, labels, threshold=cls_threshold)
    ap, aps = detection_map(predictions, truths)
    miou, ious = mean_iou(masks, true_masks)
    if len(ious) != 21:
        raise RuntimeError("Expected 21 classes with nonempty segmentation union")
    (args.out / "val_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    with (args.out / "per_image.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (args.out / "error_index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "original_image", "classification_missed", "classification_extra",
                         "det_gt", "det_misses", "det_false_positives", "missed_pottedplants", "chair_iou"])
        for row in rows:
            det, cls = row["detection"], row["classification"]
            writer.writerow([row["image_id"], row["image"], "|".join(cls["missed"]), "|".join(cls["false_positive"]),
                             len(det["ground_truth"]), len(det["missed_gt_indices"]),
                             sum(b["matched_gt_index"] is None for b in det["predictions"]),
                             plant_misses(row), row["segmentation_iou_ground_truth_foreground"].get("chair", "")])
    export_examples(rows, args.data, args.out)
    result = {"epoch": 21, "images": len(rows), "f1": f1, "mAP50": ap, "mIoU": miou,
              "mean": (f1 + ap + miou) / 3, "per_class_ap": dict(zip(names, aps)),
              "per_class_iou": dict(zip(["background"] + names, ious)),
              "per_class_f1": {n: macro_f1(probabilities[:, c:c+1], labels[:, c:c+1], cls_threshold, 1)
                               for c, n in enumerate(names)},
              "checkpoint_reference_metrics": {k: reference[k] for k in ("f1", "mAP50", "mIoU", "mean") if k in reference},
              "weights": args.weights.name, "precision": "bf16" if use_bf16 else "fp32",
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "torch": str(torch.__version__), "timm": timm.__version__, "batch": args.batch, "workers": args.workers,
              "settings": {k: cfg[k] for k in ("seed", "train_ratio", "canvas", "class_threshold", "score_threshold", "nms_iou")}}
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["epoch", "images", "f1", "mAP50", "mIoU", "mean"]}), flush=True)


if __name__ == "__main__":
    main()
