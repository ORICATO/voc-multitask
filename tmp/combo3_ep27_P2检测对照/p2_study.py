"""Paired FCOS and P2-head continuation on the fixed 512-pixel ep27 student."""
import copy
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

import candidates
from candidates import CandidateImage
from p2_metrics import match_ground_truth, small_targets
from run_combo3 import SHA256, load_model, read_test_truth, test_image
from seg_study import confusion, cpu_state, ious, save_state, write_csv, write_json
from train_heads import _Views, _order_hash, _pack, _plan
from variants import P2DetectionHead
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import detection_map, macro_f1
from voc_kd_inputs.overall_rules import apply_cls, apply_seg, prepare
from voc_kd_inputs.voc_heads import VOC_CLASSES
from voc_kd_inputs.voc_heads.detection import _classwise_nms as stock_nms


ROOT = globals().get("ROOT", Path(__file__).resolve().parents[2])
COURSE = globals().get("COURSE", Path(r"大作业"))
ARCHIVE = globals().get("ARCHIVE", Path(r"大作业/最终交付.zip"))
DATASET = COURSE / "VOCdataset"
OUT = ROOT / "outputs" / "combo3_ep27_P2检测对照"
TEMP = ROOT / "tmp" / "combo3_ep27_P2检测对照"
REFERENCE = ROOT / "outputs" / "combo3_ep27_分割优化" / "summary.json"
PARTITION = ROOT / "outputs" / "INIT-KD_ep29_提交分优化" / "results.json"
DEVICE = torch.device("cuda")
CANVAS, SEED, EPOCHS, EFFECTIVE_BATCH = 512, 42, 6, 8
OPTIMIZER = {"lr": 5e-5, "weight_decay": .01}
ARMS = ("fcos_ft", "p2_ft")
RECIPES = ("ep27", *ARMS)
MODES = ("native", "joint")
KEYS = ("macro_f1", "mAP50", "mIoU", "mean")
STAGES = ("raw_iou", "score_iou", "topk_iou", "nms_iou", "cap_iou")


def settings(train_ids):
    return {
        "starting_checkpoint_sha256": SHA256, "starting_epoch": 27, "canvas": CANVAS,
        "seed": SEED, "epochs": EPOCHS, "effective_batch": EFFECTIVE_BATCH,
        "optimizer": OPTIMIZER, "gradient_clip": 5., "optimizer_steps": EPOCHS * math.ceil(len(train_ids) / EFFECTIVE_BATCH),
        "checkpoint_rule": "sixth epoch for both arms",
        "frozen": ["shared_backbone", "classification_head", "segmentation_head"],
        "P2_strides": list(P2DetectionHead.strides), "detector_score": .05, "topk_per_level": 1000,
        "nms_iou": .60, "max_boxes_per_image": 100, "joint_mask_score_alpha": .50,
        "joint_segmentation": "image_and_box", "joint_classification": "box_and_mask",
        "small_area_at_512_exclusive": 1024, "dense_image_count_at_least": 4,
        "training_arms": ARMS, "measured_recipes": RECIPES,
    }


def same(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def train_epoch(model, heads, opt, dataset, epoch, physical):
    for head in heads.values():
        head.train()
    views = _Views(dataset)
    order = _plan(dataset.ids, epoch)
    totals = {name: torch.zeros(3, device=DEVICE) for name in ARMS}
    started = time.monotonic()
    for offset in range(0, len(order), EFFECTIVE_BATCH):
        examples = order[offset:offset + EFFECTIVE_BATCH]
        for optimizer in opt.values():
            optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(examples), physical):
            batch = _pack([views[i] for i in examples[start:start + physical]], ("detection",))
            count = len(batch["geometry"])
            with torch.no_grad():
                features = model.backbone(batch["images"].to(DEVICE))
            for name in ARMS:
                head = heads[name]
                parts = head.losses(head(features), batch["targets"], batch["geometry"])
                losses = torch.stack([parts[key] for key in ("focal", "giou", "centerness")])
                (losses.sum() * count / len(examples)).backward()
                totals[name] += losses.detach() * count
                del parts, losses
        for name in ARMS:
            torch.nn.utils.clip_grad_norm_(heads[name].parameters(), 5., error_if_nonfinite=True)
            opt[name].step()
        if (offset // EFFECTIVE_BATCH + 1) % 50 == 0:
            print(f"epoch {epoch}/{EPOCHS}: {offset+len(examples)}/{len(order)} images "
                  f"({time.monotonic()-started:.1f}s)", flush=True)
    return (
        {name: (value / len(dataset)).cpu().tolist() for name, value in totals.items()},
        _order_hash(dataset.ids, order),
        time.monotonic() - started,
    )


def cpu_detection(detection, scores=None):
    return {"boxes": detection["boxes"].cpu().numpy(), "labels": detection["labels"].cpu().numpy(),
            "scores": (detection["scores"] if scores is None else scores).cpu().numpy()}


def cpu_nms(boxes, scores, labels, threshold, max_detections):
    """Run the same stable stock suppression without per-box GPU synchronization."""
    keep = stock_nms(boxes.cpu(), scores.cpu(), labels.cpu(), threshold, max_detections)
    return keep.to(boxes.device)


@torch.inference_mode()
def monitor_dev(model, heads, data, indices, *, batch=2):
    results = {name: [] for name in ARMS}
    truth = []
    for head in heads.values():
        head.eval()
    for start in range(0, len(indices), batch):
        rows = [data[i] for i in indices[start:start + batch]]
        features = model.backbone(torch.stack([row["image"] for row in rows]).to(DEVICE))
        geometry = [row["geometry"] for row in rows]
        truth.extend({"boxes": row["original_boxes"].numpy(), "labels": row["original_labels"].numpy()} for row in rows)
        for name, head in heads.items():
            results[name].extend(cpu_detection(item) for item in head.predict(head(features), geometry))
    return {name: detection_map(predictions, truth)[0] for name, predictions in results.items()}


def train_heads(model, dataset, val_data, dev_idx, locked):
    original = model.heads.detection
    heads = {"fcos_ft": copy.deepcopy(original).requires_grad_(True),
             "p2_ft": P2DetectionHead(copy.deepcopy(original)).requires_grad_(True)}
    opt = {name: torch.optim.AdamW(head.parameters(), **OPTIMIZER) for name, head in heads.items()}
    start, physical, history = 1, 2, []
    resume = TEMP / "resume_train.pth"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["locked"] != locked or state["train_ids"] != dataset.ids:
            raise ValueError("Resume file is for a different experiment")
        for name in ARMS:
            heads[name].load_state_dict(state["heads"][name], strict=True)
            opt[name].load_state_dict(state["optimizers"][name])
        start, physical, history = state["epoch"] + 1, state["physical"], state["history"]
        print(f"Resuming after complete epoch {start-1}", flush=True)
        del state
    else:
        image = val_data[dev_idx[0]]["image"][None].to(DEVICE)
        with torch.inference_mode():
            features = model.backbone(image)
            baseline, fcos = original(features), heads["fcos_ft"](features)
            extended = heads["p2_ft"](features)
            assert extended[0].class_logits.shape[-2:] == (128, 128)
            for source, stock, p2 in zip(baseline, fcos, extended[1:], strict=True):
                for a, b, c in zip(source, stock, p2, strict=True):
                    same(a, b)
                    same(a, c)
        print("P2 initialization verified: original P3–P7 outputs match exactly.", flush=True)

    for epoch in range(start, EPOCHS + 1):
        initial = {name: cpu_state(head) for name, head in heads.items()}
        initial_opt = copy.deepcopy({name: optimizer.state_dict() for name, optimizer in opt.items()})
        while True:
            try:
                values, order_hash, elapsed = train_epoch(model, heads, opt, dataset, epoch, physical)
                break
            except torch.cuda.OutOfMemoryError as error:
                if physical == 1:
                    raise
                error.__traceback__ = None
            physical //= 2
            for name in ARMS:
                opt[name].zero_grad(set_to_none=True)
                heads[name].load_state_dict(initial[name], strict=True)
                opt[name].load_state_dict(initial_opt[name])
            torch.cuda.empty_cache()
            print(f"Repeating entire paired epoch {epoch} with physical batch {physical}", flush=True)
        del initial, initial_opt
        torch.cuda.empty_cache()
        dev_metrics = monitor_dev(model, heads, val_data, dev_idx, batch=physical)
        for name in ARMS:
            focal, giou, centerness = values[name]
            row = {"recipe": name, "epoch": epoch, "train_images": len(dataset), "order_sha256": order_hash,
                   "physical_batch": physical, "effective_batch": EFFECTIVE_BATCH,
                   "optimizer_steps": math.ceil(len(dataset)/EFFECTIVE_BATCH),
                   "train_focal": focal, "train_giou": giou, "train_centerness": centerness,
                   "dev_native_mAP50": dev_metrics[name], "elapsed_shared_train_seconds": elapsed}
            history.append(row)
            print(f"{name} e{epoch}: focal {focal:.5f}, GIoU {giou:.5f}, center {centerness:.5f}, "
                  f"dev native mAP50 {dev_metrics[name]:.5f}", flush=True)
        write_csv(OUT / "training.csv", history)
        save_state(resume, {"locked": locked, "train_ids": dataset.ids, "epoch": epoch,
                            "physical": physical, "history": history,
                            "heads": {name: cpu_state(head) for name, head in heads.items()},
                            "optimizers": {name: optimizer.state_dict() for name, optimizer in opt.items()}})
    for name in ARMS:
        save_state(OUT / f"{name}_head.pth", {"starting_sha256": SHA256, "starting_epoch": 27,
                                            "extra_epochs": EPOCHS, "recipe": name,
                                            "head": cpu_state(heads[name])})
    return heads


@torch.inference_mode()
def collect(model, heads, ids, fetch, dataset_name, *, batch=2):
    heads = {"ep27": model.heads.detection, **heads}
    for head in heads.values():
        head.eval()
    predictions = {name: {mode: [] for mode in MODES} for name in RECIPES}
    traces, class_truth, det_truth = [], [], []
    started = time.monotonic()
    for offset in range(0, len(ids), batch):
        rows = [fetch(i) for i in range(offset, min(offset + batch, len(ids)))]
        geom = [row["geometry"] for row in rows]
        features = model.backbone(torch.stack([row["image"] for row in rows]).to(DEVICE))
        classification = model.heads.classification
        probability, present = classification.predict(classification(features[-1], geom), .50)
        segmentation = model.heads.segmentation
        logits = segmentation(features)
        native_masks = segmentation.predict(logits, geom)
        detections = {name: head(features) for name, head in heads.items()}
        if offset == 0:
            baseline_check = heads["ep27"].predict(detections["ep27"], geom, score_threshold=.05, nms_iou=.60)
        for i, row in enumerate(rows):
            geo = geom[i]
            truth = row["truth_detection"]
            gt_mask = row["truth_mask"]
            native_mask = native_masks[i]
            nat = confusion(native_mask.cpu().numpy(), gt_mask)
            native_cls = present[i].cpu().numpy()
            gt = {k: torch.as_tensor(value) for k, value in truth.items()}
            small = small_targets(truth["boxes"], geo.original_size)
            class_truth.append(row["class_labels"])
            det_truth.append(truth)
            for name, raw in detections.items():
                decode = CandidateImage(raw, i, geo, getattr(heads[name], "strides", None))
                det, trace = decode.run(score=.05, topk=1000, nms=.60, truth=gt)
                if name == "ep27" and offset == 0:
                    for field in ("boxes", "labels", "scores"):
                        same(det[field], baseline_check[i][field])
                context = prepare({"class_probabilities": probability[i], "mask": native_mask, **det}, logits[i], geo)
                adjusted = det["scores"] * (.50 + .50 * (4 * context.support).clamp(max=1).sqrt())
                joint_det = cpu_detection(det, adjusted)
                native_det = cpu_detection(det)
                joint_seg = apply_seg(context, "image_and_box").cpu().numpy()
                joint_cls = apply_cls(context, "box_and_mask").cpu().numpy()
                predictions[name]["native"].append((native_cls, native_det, nat))
                predictions[name]["joint"].append((joint_cls, joint_det, confusion(joint_seg, gt_mask)))
                match_native = match_ground_truth(native_det, truth)
                match_joint = match_ground_truth(joint_det, truth)
                assert len(trace) == len(match_native) == len(match_joint)
                traces.extend({"dataset": dataset_name, "recipe": name, "image": row["image_id"],
                               "target_index": j, "class_id": int(truth["labels"][j]),
                               "class": VOC_CLASSES[int(truth["labels"][j])-1],
                               "small": int(small[j]), "dense": int(len(trace) >= 4), **t,
                               "native_match": int(match_native[j]), "joint_match": int(match_joint[j])}
                              for j, t in enumerate(trace))
        count = offset + len(rows)
        if offset == 0 or count == len(ids) or (offset // batch + 1) % 32 == 0:
            print(f"{dataset_name}: {count}/{len(ids)} on all three configurations "
                  f"({time.monotonic()-started:.1f}s)", flush=True)
    return predictions, np.asarray(class_truth), det_truth, traces


def summarize(dataset, preds, cls, det, groups):
    rows, classes = [], []
    for name in RECIPES:
        for mode in MODES:
            for group, indices in groups.items():
                cls_ref = cls[indices]
                det_ref = [det[i] for i in indices]
                batch = [preds[name][mode][i] for i in indices]
                xy = np.asarray([item[0] for item in batch])
                f1 = macro_f1(xy, cls_ref)
                predictions = [item[1] for item in batch]
                ap50, ap_by_class = detection_map(predictions, det_ref)
                ap75, ap75_by_class = detection_map(predictions, det_ref, iou_threshold=.75)
                miou, iou_by_class = ious(sum(item[2] for item in batch))
                rows.append({"dataset": dataset, "group": group, "recipe": name, "mode": mode, "images": len(indices),
                             "macro_f1": f1, "mAP50": ap50, "mAP75": ap75, "mIoU": miou, "mean": (f1 + ap50 + miou)/3})
                for i, cls_name in enumerate(VOC_CLASSES):
                    classes.append({"dataset": dataset, "group": group, "recipe": name, "mode": mode, "class": cls_name,
                                    "f1": macro_f1(xy[:, i:i+1], cls_ref[:, i:i+1], num_classes=1),
                                    "ap50": ap_by_class[i], "ap75": ap75_by_class[i], "iou": float(iou_by_class[i+1])})
                classes.append({"dataset": dataset, "group": group, "recipe": name, "mode": mode, "class": "background",
                                "f1": "", "ap50": "", "ap75": "", "iou": float(iou_by_class[0])})
    return rows, classes


def count_stages(dataset, traces, ids_by_group):
    records = []
    for recipe in RECIPES:
        for group, ids in ids_by_group.items():
            arm = [t for t in traces if t["recipe"] == recipe and t["image"] in ids]
            for population in ("all", "small", "dense"):
                rows = [t for t in arm if population == "all" or t[population]]
                records.append({"dataset": dataset, "group": group, "recipe": recipe, "population": population,
                                "targets": len(rows),
                                **{key.removesuffix("_iou") + "_hits": sum(t[key] >= .50 for t in rows) for key in STAGES},
                                "native_match": sum(t["native_match"] for t in rows),
                                "joint_match": sum(t["joint_match"] for t in rows)})
    return records


def check_reference(dataset, rows):
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))[dataset]
    saved = {r["mode"]: r for r in reference if r["recipe"] == "ep27"}
    for row in rows:
        if row["recipe"] != "ep27" or row["group"] != "all":
            continue
        diffs = {k: abs(row[k]-saved[row["mode"]][k]) for k in KEYS}
        if max(diffs.values()) > .001:
            raise ValueError(f"{dataset} {row['mode']} baseline differs from prior evaluation: {diffs}")


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "summary.json").exists():
        raise FileExistsError("The study already has a complete summary")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = globals().get("WARM_MODEL")
    if model is None:
        model, _ = load_model(ARCHIVE, DEVICE)
    model.eval().requires_grad_(False)
    train_ids, val_ids = split_ids(DATASET)
    part = json.loads(PARTITION.read_text(encoding="utf-8"))
    dev_set, hold_set = set(part["dev_ids"]), set(part["hold_ids"])
    test_ids = (DATASET / "split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(train_ids)) == 1258 and len(set(val_ids)) == 315 and len(set(test_ids)) == 700
    assert not (set(train_ids) & set(val_ids) or set(train_ids + val_ids) & set(test_ids))
    assert len(dev_set) == 157 and len(hold_set) == 158 and not (dev_set & hold_set) and dev_set | hold_set == set(val_ids)
    dev = [i for i, image_id in enumerate(val_ids) if image_id in dev_set]
    hold = [i for i, image_id in enumerate(val_ids) if image_id in hold_set]
    training = VOCMultiTask(str(DATASET), train_ids, train=False, canvas=CANVAS)
    val_data = VOCMultiTask(str(DATASET), val_ids, train=False, canvas=CANVAS, with_original=True)
    locked = settings(train_ids)
    write_json(OUT / "locked_configurations.json", locked)
    heads = train_heads(model, training, val_data, dev, locked)
    print("Both trained detection heads locked after the same six epochs.", flush=True)
    candidates._classwise_nms = cpu_nms

    def fetch_val(i):
        row = val_data[i]
        row["class_labels"] = row["class_labels"].numpy()
        row["truth_detection"] = {"boxes": row["original_boxes"].numpy(), "labels": row["original_labels"].numpy()}
        row["truth_mask"] = row["original_mask"].numpy()
        return row

    bundle, cls, det, traces = collect(model, heads, val_ids, fetch_val, "validation315")
    val_groups = {"all": list(range(315)), "development": dev, "verification": hold}
    val_scores, val_classes = summarize("validation315", bundle, cls, det, val_groups)
    val_counts = count_stages("validation315", traces, {"all": set(val_ids), "development": dev_set, "verification": hold_set})
    check_reference("validation", val_scores)
    write_csv(OUT / "validation.csv", val_scores)
    write_csv(OUT / "validation_candidate_stages.csv", traces)
    write_csv(OUT / "validation_candidate_counts.csv", val_counts)
    del bundle, cls, det, traces
    ranking = sorted((r for r in val_scores if r["group"] == "verification" and r["mode"] == "joint"),
                     key=lambda r: -r["mean"])
    write_json(OUT / "before_700.json", {"validation_recipe_order": [r["recipe"] for r in ranking],
                                        "measured_on_700": RECIPES})
    print("315 results saved; evaluating all three configurations on 700.", flush=True)

    labels = COURSE / "VOC700训练集.zip"
    with zipfile.ZipFile(labels) as archive:
        assert archive.read("split_test.txt").decode("utf-8-sig").split() == test_ids
    cls_truth, det_truth, masks = read_test_truth(labels, test_ids)

    def fetch_test(i):
        image, geo = test_image(DATASET, test_ids[i])
        return {"image": image, "geometry": geo, "image_id": test_ids[i],
                "class_labels": cls_truth[i], "truth_detection": det_truth[i], "truth_mask": masks[i]}

    bundle, cls, det, traces = collect(model, heads, test_ids, fetch_test, "test700")
    test_scores, test_classes = summarize("test700", bundle, cls, det, {"all": list(range(700))})
    test_counts = count_stages("test700", traces, {"all": set(test_ids)})
    check_reference("test", test_scores)
    write_csv(OUT / "test.csv", test_scores)
    write_csv(OUT / "test_candidate_stages.csv", traces)
    write_csv(OUT / "test_candidate_counts.csv", test_counts)
    write_csv(OUT / "candidate_counts.csv", val_counts + test_counts)
    write_csv(OUT / "per_class.csv", val_classes + test_classes)
    write_csv(OUT / "comparison.csv", val_scores + test_scores)
    write_json(OUT / "summary.json", {"checkpoint_sha256": SHA256,
                                     "splits": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
                                     "epochs_per_trained_recipe": EPOCHS,
                                     "optimizer_steps_per_trained_recipe": locked["optimizer_steps"],
                                     "evaluation_nms": "stock classwise suppression on CPU",
                                     "validation": [r for r in val_scores if r["group"] == "all"],
                                     "test": test_scores,
                                     "candidates": [r for r in val_counts + test_counts if r["group"] == "all"]})
    print(f"All three configurations evaluated on both data splits. Outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
