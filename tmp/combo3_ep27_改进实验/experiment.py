"""Reproduce the fixed checkpoint, diagnose candidate loss, then test locked improvements."""
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from candidates import CandidateImage
from run_combo3 import SHA256, SCORES, export_image, load_model, read_test_truth
from train_heads import optimizers_for, train_epoch
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import confusion_matrix, detection_map, macro_f1
from voc_kd_inputs.overall_rules import apply_cls, apply_seg, apply_selected, prepare
from voc_kd_inputs.voc_heads import VOC_CLASSES


ROOT = globals().get("ROOT", Path(__file__).resolve().parents[2])
COURSE = globals().get("COURSE", Path(r"大作业"))
ARCHIVE = globals().get("ARCHIVE", Path(r"大作业/最终交付.zip"))
REF = ROOT / "outputs" / "combo3_ep27_VOC700" / "metrics.json"
OUTPUT = ROOT / "outputs" / "combo3_ep27_改进实验"
DATASET = COURSE / "VOCdataset"
JOINT = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}
BASE = (.05, 1000, .60, .35)
REPLAY = {
    "score025": (.025, 1000, .60, .35), "top2000": (.05, 2000, .60, .35),
    "nms065": (.05, 1000, .65, .35), "nms070": (.05, 1000, .70, .35),
    "mask020": (.05, 1000, .60, .20), "mask050": (.05, 1000, .60, .50),
}
DEV_PARTITION = ROOT / "outputs" / "INIT-KD_ep29_提交分优化" / "results.json"
DEVICE = torch.device("cuda")


def json_file(path, data):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def to_record(item):
    return {key: item[key].cpu().numpy() for key in ("class_present", "boxes", "labels", "scores", "mask")}


def pack_joint(item, seg_sample, geo, alpha, *, check=False):
    ctx = prepare(item, seg_sample, geo)
    support = ctx.support
    adjusted = ctx.scores * ((1 - alpha) + alpha * (4 * support).clamp(max=1).sqrt())
    joint = {**item, "class_present": apply_cls(ctx, "box_and_mask"), "scores": adjusted,
             "mask": apply_seg(ctx, "image_and_box")}
    if check:
        stock = apply_selected(item, seg_sample, geo, JOINT)
        for key in ("class_present", "scores", "mask"):
            torch.testing.assert_close(joint[key], stock[key], rtol=0, atol=0)
    extra = {key: val.cpu().numpy() for key, val in {
        "p": ctx.p, "d": ctx.det_max,
        "s10": ctx.per_class_max(ctx.scores * (support >= .10)),
        "s20": ctx.per_class_max(ctx.scores * (support >= .20)),
    }.items()}
    return to_record(joint), extra


@torch.inference_mode()
def collect(model, dataset, configs, *, batch=4, truth=None, trace_rows=None, stock_check=False, name=""):
    model.eval()
    result = {key: {"native": [], "joint": [], "gate": []} for key in configs}
    sizes = []
    started = time.monotonic()
    trace_start = len(trace_rows) if trace_rows is not None else 0
    strides = getattr(model.heads.detection, "strides", None)
    try:
        for start in range(0, len(dataset), batch):
            samples = [dataset[i] for i in range(start, min(start + batch, len(dataset)))]
            geometries = [row["geometry"] for row in samples]
            images = torch.stack([row["image"] for row in samples]).to(DEVICE)
            outputs = model(images, geometries)
            logits = outputs["segmentation"]
            probs, present = model.heads.classification.predict(outputs["classification"], .5)
            masks = model.heads.segmentation.predict(logits, geometries)
            stock = model.heads.detection.predict(outputs["detection"], geometries) if stock_check else None
            for i, geo in enumerate(geometries):
                index = start + i
                sizes.append(geo.original_size)
                decoder = CandidateImage(outputs["detection"], i, geo, strides=strides)
                seen = {}
                for key, (threshold, topk, nms, alpha) in configs.items():
                    signature = (threshold, topk, nms)
                    if signature not in seen:
                        target = truth[index] if trace_rows is not None and key == "base" else None
                        det, trace = decoder.run(score=threshold, topk=topk, nms=nms, truth=target)
                        seen[signature] = det
                        if target is not None:
                            h, w = geo.original_size
                            for j, details in enumerate(trace):
                                xy = target["boxes"][j]
                                area = float((xy[2] - xy[0]) * (xy[3] - xy[1])) * (512 / max(h, w)) ** 2
                                trace_rows.append({"image": samples[i]["image_id"], "canvas": geo.canvas_size[0],
                                                   "class": VOC_CLASSES[int(target["labels"][j]) - 1],
                                                   "small": int(area < 1024), "dense": int(len(trace) >= 4), **details})
                    det = seen[signature]
                    if stock_check and key == "base":
                        for item in ("boxes", "labels", "scores"):
                            torch.testing.assert_close(det[item], stock[i][item], rtol=0, atol=0)
                    native = {"class_probabilities": probs[i], "class_present": present[i], "mask": masks[i], **det}
                    joint, info = pack_joint(native, logits[i], geo, alpha, check=stock_check and key == "base")
                    result[key]["native"].append(to_record(native))
                    result[key]["joint"].append(joint)
                    result[key]["gate"].append(info)
            done = start + len(samples)
            if done == len(dataset) or ((start // batch) % 16 == 15 and len(dataset) >= 300):
                print(f"{name} {done}/{len(dataset)} ({time.monotonic()-started:.1f}s)", flush=True)
    except torch.cuda.OutOfMemoryError as error:
        if batch <= 1:
            raise
        # Training and inference batches start fresh after an allocation failure.
        error.__traceback__ = None
        result = None
    if result is None:
        torch.cuda.empty_cache()
        print(f"{name}: retry at batch {batch // 2}", flush=True)
        if trace_rows is not None:
            del trace_rows[trace_start:]
        return collect(model, dataset, configs, batch=batch // 2, truth=truth, trace_rows=trace_rows,
                       stock_check=stock_check, name=name)
    return result, sizes


def score(bundle, truth, indices, gates=None, supports=None):
    indices = list(indices)
    cls = np.array([truth[i]["class_labels"].numpy() for i in indices])
    det = [truth[i] for i in indices]
    masks = [truth[i]["mask"] for i in indices]
    result = {}
    for mode in ("native", "joint"):
        records = [bundle[mode][i] for i in indices]
        present = np.array([row["class_present"] for row in records])
        if mode == "joint" and gates:
            for c, gate in gates.items():
                present[:, c] = gate_value(bundle["gate"], indices, c, gate)
        class_indices = range(20) if supports is None else supports["cls"]
        f1s = [macro_f1(present[:, c:c+1], cls[:, c:c+1], num_classes=1) for c in range(20)]
        _, ap = detection_map(records, det, iou_threshold=.50)
        _, ap75 = detection_map(records, det, iou_threshold=.75)
        labels = [r["mask"] for r in records]
        mat = confusion_matrix(labels, masks)
        tp = mat.diagonal()
        union = mat.sum(axis=0) + mat.sum(axis=1) - tp
        iou = np.divide(tp, union, out=np.zeros(21), where=union > 0)
        det_indices = range(20) if supports is None else supports["det"]
        mask_indices = np.flatnonzero(union) if supports is None else supports["seg"]
        f1 = float(np.mean([f1s[c] for c in class_indices]))
        map50 = float(np.mean([ap[c] for c in det_indices]))
        map75 = float(np.mean([ap75[c] for c in det_indices]))
        miou = float(np.mean(iou[mask_indices]))
        result[mode] = {"macro_f1": f1, "mAP50": map50, "mAP75": map75, "mIoU": miou,
                        "mean": (f1 + map50 + miou) / 3, "class_f1": f1s, "class_ap": ap,
                        "class_iou": iou.tolist(), "mask_confusion": mat.tolist()}
    return result


def gate_value(info, indices, c, gate):
    cutoff, support, kind = gate
    p = np.array([info[i]["p"][c] for i in indices])
    d = np.array([info[i]["d"][c] for i in indices])
    s = np.array([info[i][support][c] for i in indices])
    if kind in ("pottedplant", "diningtable"):
        return (p >= .5) | (s >= cutoff)
    return (p >= .5) | (d >= .75) | (s >= cutoff)


def calibrate(bundle, truth, indices):
    gates, log = {}, []
    for name in ("bottle", "chair", "diningtable", "pottedplant"):
        c = VOC_CLASSES.index(name)
        labels = np.array([int(truth[i]["class_labels"][c]) for i in indices])
        prior = np.array([bool(bundle["joint"][i]["class_present"][c]) for i in indices])
        base = macro_f1(prior[:, None], labels[:, None], num_classes=1)
        best = base
        base_fp = int(np.sum(prior & (labels == -1)))
        for support in ("s10", "s20"):
            thresholds = {"diningtable": (.40,), "pottedplant": (.50,)}.get(name, (.35, .40, .45, .50))
            for threshold in thresholds:
                opt = (threshold, support, name)
                flags = gate_value(bundle["gate"], indices, c, opt)
                f1 = macro_f1(flags[:, None], labels[:, None], num_classes=1)
                fp = int(np.sum(flags & (labels == -1)))
                log.append({"class": name, "threshold": threshold, "support": support,
                            "dev_f1": f1, "dev_fp": fp,
                            "base_f1": base, "base_fp": base_fp})
                precision_class = name in ("diningtable", "pottedplant")
                if f1 > best + 1e-10 and (not precision_class or fp < base_fp):
                    best, gates[c] = f1, opt
    return gates, log


def val_truth(dataset):
    result = []
    for i in range(len(dataset)):
        row = dataset[i]
        result.append({"image_id": row["image_id"], "class_labels": row["class_labels"],
                       "boxes": row["original_boxes"], "labels": row["original_labels"],
                       "mask": row["original_mask"].numpy()})
    return result


@torch.inference_mode()
def benchmark(model, dataset):
    times = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for i in range(32):
        sample = dataset[i]
        geometry = [sample["geometry"]]
        images = sample["image"][None].to(DEVICE)
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = model(images, geometry)
        native = model.heads.predict(outputs, geometry)
        apply_selected(native[0], outputs["segmentation"][0], geometry[0], JOINT)
        torch.cuda.synchronize()
        if i >= 8:
            times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, "measured": len(times)}


def train_variant(base_model, name, canvas, train_ids, dev_ids, truth, reference):
    task = "segmentation" if name == "seg_refine" else "detection"
    metric = "mIoU" if task == "segmentation" else "mAP50"
    torch.manual_seed(42)
    model = add_variant(copy.deepcopy(base_model), name)
    # New parameters are attached to a live model and must share the original device.
    model.to(DEVICE)
    training = VOCMultiTask(str(DATASET), train_ids, train=False, canvas=canvas)
    development = VOCMultiTask(str(DATASET), dev_ids, train=False, canvas=canvas)
    head = getattr(model.heads, task)
    baseline_head = getattr(base_model.heads, task)
    if name == "seg_refine":
        image = development[0]
        with torch.inference_mode():
            features = base_model.backbone(image["image"][None].to(DEVICE))
            torch.testing.assert_close(head(features), baseline_head(features), rtol=0, atol=0)
    physical = 2 if canvas == 640 or name == "det_p2" else 4
    optimizer = optimizers_for(model, task)
    log, best = [], None
    best_key = (-2., -2.)
    best_epoch = 0
    dev_only = list(range(len(dev_ids)))
    for epoch in range(1, 9):
        if epoch == 1:
            # A real optimizer smoke step is part of epoch 1, so a failed allocation
            # can replay the same epoch with an untouched initialization.
            initial = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            while True:
                try:
                    train_epoch(model, training, optimizer, task, epoch, physical, 0)
                    break
                except torch.cuda.OutOfMemoryError as error:
                    if physical == 1:
                        raise
                    error.__traceback__ = None
                physical //= 2
                print(f"{name}: retrying epoch 1 at physical batch {physical}", flush=True)
                head.load_state_dict(initial, strict=True)
                optimizer = optimizers_for(model, task)
                torch.cuda.empty_cache()
            del initial
        else:
            train_epoch(model, training, optimizer, task, epoch, physical, 0)
        predictions, _ = collect(model, development, {"base": BASE}, batch=physical, name=f"{name} e{epoch} dev")
        values = score(predictions["base"], truth, dev_only)["joint"]
        del predictions
        row = {"variant": name, "epoch": epoch, "canvas": canvas, "physical_batch": physical,
               **{k: values[k] for k in (*SCORES, "mAP75")}}
        log.append(row)
        print(row, flush=True)
        qualifies = values[metric] > reference[metric] and values["mean"] >= reference["mean"]
        rank = ((1 if qualifies else 0) + values[metric], values["mean"])
        if rank > best_key:
            best_key = rank
            best = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_epoch = epoch
        with (OUTPUT / "training_progress.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
    head.load_state_dict(best, strict=True)
    for key, value in base_model.state_dict().items():
        if not key.startswith(f"heads.{task}."):
            torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
    return model.eval(), best, best_epoch, log


def strata_rows(items, truth, split):
    support = {}
    for year, indices in split.items():
        support[year] = {
            "cls": set(np.flatnonzero(np.any(np.array([truth[i]["class_labels"].numpy() for i in indices]) == 1, axis=0)).tolist()),
            "det": {int(c) - 1 for i in indices for c in truth[i]["labels"]},
            "seg": {int(c) for i in indices for c in np.unique(truth[i]["mask"]) if c != 255},
        }
    common = {task: sorted(set.intersection(*(value[task] for value in support.values()))) for task in ("cls", "det", "seg")}
    rows = []
    for name, bundle, gates in items:
        for year, indices in split.items():
            result = score(bundle, truth, indices, gates, supports=common)
            for mode, value in result.items():
                rows.append({"recipe": name, "mode": mode, "year_id": year, "images": len(indices),
                             **{f"n_present_{key}": len(value) for key, value in support[year].items()},
                             **{f"n_common_{key}": len(value) for key, value in common.items()},
                             **{k: value[k] for k in (*SCORES, "mAP75")}})
    return rows, common


def run_test(model, canvas, config, gates, destination):
    from run_combo3 import evaluate
    from PIL import Image
    from voc_kd_inputs.data import MEAN, STD
    from voc_kd_inputs.voc_heads import ImageGeometry
    import zipfile

    labels = COURSE / "VOC700训练集.zip"
    ids = (DATASET / "split_test.txt").read_text(encoding="utf-8-sig").split()
    with zipfile.ZipFile(labels) as file:
        label_ids = file.read("split_test.txt").decode("utf-8-sig").split()
    assert ids == label_ids and len(set(ids)) == 700

    class Images:
        def __len__(self):
            return len(ids)

        def __getitem__(self, i):
            image_id = ids[i]
            with Image.open(DATASET / "test" / "test_images" / f"{image_id}.jpg") as raw:
                image = raw.convert("RGB")
            geo = ImageGeometry.letterbox((image.height, image.width), (canvas, canvas))
            h, w = geo.resized_size
            left, top = geo.pad_xy
            pixels = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
            array = np.zeros((canvas, canvas, 3), dtype=np.float32)
            array[top:top+h, left:left+w] = pixels / 255.0
            return {"image": torch.from_numpy(((array - MEAN) / STD).transpose(2, 0, 1).copy()),
                    "geometry": geo, "image_id": image_id}

    all_bundle, sizes = collect(model, Images(), {"base": config}, name="locked test")
    bundle = all_bundle["base"]
    for c, gate in (gates or {}).items():
        flags = gate_value(bundle["gate"], range(700), c, gate)
        for rec, present in zip(bundle["joint"], flags, strict=True):
            rec["class_present"][c] = present
    omitted = {}
    scores = evaluate({mode: bundle[mode] for mode in ("native", "joint")}, read_test_truth(labels, ids))
    for mode in ("native", "joint"):
        folder = destination / mode / "predictions"
        for task in ("classification", "detection", "segmentation"):
            (folder / task).mkdir(parents=True)
        records = bundle[mode]
        omitted[mode] = sum(export_image(folder, image_id, shape, rec)
                            for image_id, shape, rec in zip(ids, sizes, records, strict=True))
        for c, name in enumerate(VOC_CLASSES):
            text = "".join(f"{image_id}  1\n" if rec["class_present"][c] else f"{image_id} -1\n"
                           for image_id, rec in zip(ids, records, strict=True))
            (folder / "classification" / f"{name}_predictions.txt").write_text(text, encoding="utf-8", newline="\n")
    rows = [{"mode": mode, "images": 700, **{k: scores[mode][k] for k in SCORES}} for mode in ("native", "joint")]
    # The original delivery checker expects the native CSV header without a BOM.
    with (destination / "scores.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_file(destination / "metrics.json", {"epoch": 27, "validation": {"images": 315},
                                           "test": {"images": 700, **scores}, "xml_omitted_small_boxes": omitted})
    return scores


def main():
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT / "results.json").exists():
        raise FileExistsError("An existing completed experiment needs a separate output directory")
    torch.set_num_threads(4)
    model = globals().get("WARM_MODEL")
    if model is None:
        model, _ = load_model(ARCHIVE, DEVICE)
    model.eval()
    train_ids, val_ids = split_ids(DATASET)
    ids = json.loads(DEV_PARTITION.read_text(encoding="utf-8"))
    dev_set, hold_set = set(ids["dev_ids"]), set(ids["hold_ids"])
    assert len(train_ids) == 1258 and len(val_ids) == 315 and not (set(train_ids) & set(val_ids))
    assert len(dev_set) == 157 and len(hold_set) == 158 and not (dev_set & hold_set)
    assert dev_set | hold_set == set(val_ids)
    dev = [i for i, sid in enumerate(val_ids) if sid in dev_set]
    hold = [i for i, sid in enumerate(val_ids) if sid in hold_set]
    all_indices = list(range(315))
    by_year = {year: [i for i, sid in enumerate(val_ids) if sid.startswith(year)] for year in ("2008", "2009", "2010")}
    val_data = {w: VOCMultiTask(str(DATASET), val_ids, train=False, canvas=w, with_original=True) for w in (512, 640)}
    truth = val_truth(val_data[512])
    trace = []
    baseline, _ = collect(model, val_data[512], {"base": BASE, **REPLAY}, truth=truth, trace_rows=trace,
                          stock_check=True, name="512 baseline/replay")
    overall = score(baseline["base"], truth, all_indices)
    published = json.loads(REF.read_text(encoding="utf-8"))["validation"]
    for mode in ("native", "joint"):
        amount = max(abs(overall[mode][k] - published[mode][k]) for k in SCORES)
        assert amount <= .001, (mode, amount)
    print("512 parity and recorded metric regression passed", flush=True)
    larger, _ = collect(model, val_data[640], {"base": BASE}, truth=truth, trace_rows=trace,
                        stock_check=True, name="640 baseline")
    csv_file(OUTPUT / "candidate_stages.csv", trace)
    buckets = []
    for canvas in (512, 640):
        for split_name, images in (("all", set(val_ids)), ("development", dev_set), ("verification", hold_set)):
            for group in ("all", "small", "dense"):
                rows = [r for r in trace if r["image"] in images and r["canvas"] == canvas and (group == "all" or r[group])]
                buckets.append({"canvas": canvas, "split": split_name, "group": group, "targets": len(rows),
                                **{k.removesuffix("_iou") + "_hits": sum(r[k] >= .50 for r in rows) for k in
                                   ("raw_iou", "score_iou", "topk_iou", "nms_iou", "cap_iou")}})
    csv_file(OUTPUT / "candidate_summary.csv", buckets)
    speed = {str(size): benchmark(model, data) for size, data in val_data.items()}
    json_file(OUTPUT / "performance.json", speed)
    base_dev = score(baseline["base"], truth, dev)["joint"]
    base_hold = score(baseline["base"], truth, hold)["joint"]

    # Decide training from the development set only, once, before looking at trained candidate scores.
    dev_small_512 = [r for r in trace if r["image"] in dev_set and r["canvas"] == 512 and r["small"]]
    dev_small_640 = [r for r in trace if r["image"] in dev_set and r["canvas"] == 640 and r["small"]]
    missed = sum(r["cap_iou"] < .5 for r in dev_small_512)
    missing_at_raw = sum(r["raw_iou"] < .5 for r in dev_small_512)
    raw_gain = sum(r["raw_iou"] >= .5 for r in dev_small_640) - sum(r["raw_iou"] >= .5 for r in dev_small_512)
    decision = {"dev_small_total": len(dev_small_512), "missed_at_final": missed,
                "missed_at_raw_geometry": missing_at_raw, "raw_gain_640": raw_gain}
    arm = ("det_640" if raw_gain > 0 else "det_p2") if missed and 2 * missing_at_raw >= missed else None
    decision["detector_training"] = arm
    print(f"Detector branch: {decision}", flush=True)
    json_file(OUTPUT / "detector_decision.json", decision)

    recipes = {"base512": (baseline["base"], 512, BASE, None, None),
               "base640": (larger["base"], 640, BASE, None, None)}
    for name in REPLAY:
        recipes[name] = (baseline[name], 512, REPLAY[name], None, None)
    gates, gate_table = calibrate(baseline["base"], truth, dev)
    csv_file(OUTPUT / "classification_gates.csv", gate_table)
    recipes["cls_gate"] = (baseline["base"], 512, BASE, None, gates)
    training = []
    states = {}
    dev_ids = [val_ids[i] for i in dev]
    dev_truth = [truth[i] for i in dev]
    global add_variant
    from variants import add_variant
    for name in ("seg_refine", arm):
        if name is None:
            continue
        size = 640 if name == "det_640" else 512
        branch, weight, epoch, log = train_variant(model, name, size, train_ids, dev_ids, dev_truth, base_dev)
        training.extend(log)
        states[name] = weight
        torch.save({"variant": name, "epoch": epoch, "starting_sha256": SHA256, "head": weight}, OUTPUT / f"{name}_head.pth")
        scored, _ = collect(branch, val_data[size], {"base": BASE}, name=name)
        recipes[name] = (scored["base"], size, BASE, name, None)
        del branch
    csv_file(OUTPUT / "training.csv", training)

    def targets(name):
        if name == "seg_refine":
            return ["mIoU"]
        if name == "cls_gate":
            return ["macro_f1"]
        return ["mAP50"]

    def passes(candidate, ref, checks, *, holdout=False):
        return (candidate["mean"] > ref["mean"] if holdout else candidate["mean"] >= ref["mean"]) and all(
            candidate[k] > ref[k] for k in checks
        )

    developed = {name: score(r[0], truth, dev, r[4]) for name, r in recipes.items()}
    standalone_dets = [name for name in recipes if name not in ("base512", "seg_refine", "cls_gate")
                       and passes(developed[name]["joint"], base_dev, ["mAP50"])]
    best_det = max(standalone_dets, key=lambda n: (developed[n]["joint"]["mAP50"], developed[n]["joint"]["mean"]),
                   default=None)
    components = {name for name in ("cls_gate", "seg_refine") if passes(developed[name]["joint"], base_dev, targets(name))}
    if best_det:
        components.add(best_det)
    combined_model = None
    if len(components) >= 2:
        det_recipe = recipes[best_det] if best_det else recipes["base512"]
        _, size, config, det_state, _ = det_recipe
        combined_model = copy.deepcopy(model)
        for variant in (det_state, "seg_refine" if "seg_refine" in components else None):
            if variant:
                combined_model = add_variant(combined_model, variant)
                combined_model.to(DEVICE)
                active = "segmentation" if variant == "seg_refine" else "detection"
                getattr(combined_model.heads, active).load_state_dict(states[variant], strict=True)
        data, _ = collect(combined_model, val_data[size], {"base": config}, name="locked combined")
        cg = gates if "cls_gate" in components else None
        recipes["combined"] = (data["base"], size, config, "combined", cg)
        developed["combined"] = score(data["base"], truth, dev, cg)

    checks = {name: targets(name) for name in recipes}
    if "combined" in recipes:
        checks["combined"] = sorted({m for name in components for m in targets(name)})
    # All choices and their priority are fixed before computing the verification metrics.
    priorities = sorted(
        (name for name in recipes if name != "base512" and passes(developed[name]["joint"], base_dev, checks[name])),
        key=lambda n: -developed[n]["joint"]["mean"],
    )
    json_file(OUTPUT / "development_lock.json", {"ranked": priorities, "best_detector": best_det,
                                                "combined_components": sorted(components), "gates": gates})
    verified = {name: score(r[0], truth, hold, r[4]) for name, r in recipes.items()}
    promoted = next((name for name in priorities if passes(verified[name]["joint"], base_hold, checks[name], holdout=True)),
                    None)

    details = {}
    comparison = []
    class_rows = []
    for name, r in recipes.items():
        scores = {"development": developed[name], "verification": verified[name], "all": score(r[0], truth, all_indices, r[4])}
        details[name] = scores
        for group, values in scores.items():
            for mode, value in values.items():
                comparison.append({"recipe": name, "mode": mode, "group": group,
                                   "canvas": r[1], **{k: value[k] for k in (*SCORES, "mAP75")}})
                if group == "all":
                    names = ("background", *VOC_CLASSES)
                    for j, cls in enumerate(names):
                        class_rows.append({"recipe": name, "mode": mode, "class": cls,
                                           "f1": value["class_f1"][j-1] if j else "",
                                           "ap50": value["class_ap"][j-1] if j else "", "iou": value["class_iou"][j]})
    csv_file(OUTPUT / "comparison.csv", comparison)
    csv_file(OUTPUT / "class_results.csv", class_rows)
    contenders = [(name, recipes[name][0], recipes[name][4]) for name in ("base512", "base640", "seg_refine")]
    if arm:
        contenders.append((arm, recipes[arm][0], None))
    if promoted and promoted not in {item[0] for item in contenders}:
        contenders.append((promoted, recipes[promoted][0], recipes[promoted][4]))
    yearly, common = strata_rows(contenders, truth, by_year)
    csv_file(OUTPUT / "year_strata.csv", yearly)
    test = None
    print(f"Verification complete, promoted: {promoted}", flush=True)
    if promoted:
        _, size, config, state, selected_gates = recipes[promoted]
        if state == "combined":
            deployed = combined_model
        elif state:
            deployed = add_variant(copy.deepcopy(model), state)
            deployed.to(DEVICE)
            active = "segmentation" if state == "seg_refine" else "detection"
            getattr(deployed.heads, active).load_state_dict(states[state], strict=True)
        else:
            deployed = model
        json_file(OUTPUT / "locked_recipe.json",
                  {"recipe": promoted, "canvas": size, "decode": config, "gates": selected_gates, "head": state,
                   "parts": sorted(components) if state == "combined" else [], "starting_sha256": SHA256})
        test = run_test(deployed, size, config, selected_gates, OUTPUT / "test")
    json_file(OUTPUT / "results.json",
              {"starting_sha256": SHA256, "baseline_identity": True, "splits": {
                  "train": len(train_ids), "development": len(dev), "verification": len(hold),
                  "years": {year: len(indices) for year, indices in by_year.items()}},
               "detector_decision": decision, "performance": speed, "gates": gates, "common_year_classes": common,
               "development_rank": priorities, "combined_components": sorted(components),
               "promoted": promoted, "scores": details, "test": test})
    print(f"Results saved to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
