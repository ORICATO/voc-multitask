"""Reproduce the deployed ep27 and compare six fixed suppression policies."""
import json
import time
import zipfile

import numpy as np
import torch

from candidates import CandidateImage
from run_combo3 import SHA256, read_test_truth, test_image
from seg_study import confusion, ious, write_csv, write_json
from suppression import box_matches, select_boxes
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import detection_map, macro_f1
from voc_kd_inputs.overall_rules import _restored, apply_cls, apply_seg, prepare


ROOT, COURSE, MODEL = globals()["ROOT"], globals()["COURSE"], globals()["MODEL"]
DATASET = COURSE / "VOCdataset"
OUT = ROOT / "outputs" / "combo3_ep27_重复框复评"
DEVICE = torch.device("cuda")
RECIPES = ("base", "hard055", "hard050", "post055", "rank_hard060", "rank_soft060")
MODES = ("native", "joint")
KEYS = ("macro_f1", "mAP50", "mIoU", "mean")
SENTINELS = {"2009_004455", "2009_004890", "2008_005399"}


def decode_before_nms(candidate):
    boxes, labels, scores = [], [], []
    for level in candidate.levels:
        point, cls = torch.where(level.scores > .05)
        values = level.scores[point, cls]
        if values.numel() > 1000:
            values, index = values.topk(1000)
            point, cls = point[index], cls[index]
        valid = level.valid_boxes[point]
        boxes.append(level.boxes[point[valid]])
        labels.append(cls[valid] + 1)
        scores.append(values[valid])
    return {"boxes": torch.cat(boxes), "labels": torch.cat(labels), "scores": torch.cat(scores)}


def to_cpu(det):
    return {key: value.cpu().numpy() for key, value in det.items()}


def choose(det, values, nms, *, floor=-np.inf, soft=False):
    return select_boxes(det["boxes"], values, det["labels"], nms, floor=floor, soft=soft)


def prune(det, keep, scores):
    return {"boxes": det["boxes"][keep], "labels": det["labels"][keep], "scores": scores}


def case_stats(det, truth, geo):
    hits, _, _ = box_matches(det, truth)
    hi, fp, dup = box_matches(det, truth, .50)
    wh = truth["boxes"][:, 2:] - truth["boxes"][:, :2]
    small = wh.prod(axis=1) * (512 / max(geo.original_size)) ** 2 < 32 ** 2
    return {"boxes": len(det["scores"]), "boxes_050": int((det["scores"] >= .50).sum()),
            "targets": len(hi), "tp_050": int(hi.sum()), "fp_050": int(fp), "duplicate_fp_050": int(dup),
            "fn_050": len(hi) - int(hi.sum()), "matched_all": int(hits.sum()),
            "small_targets": int(small.sum()), "small_matched": int((small & hits).sum()),
            "dense": int(len(hi) >= 4)}


def joint_record(pool, cpu, clipped, ranks, p, mask, logits, geo, restored, support, gt_mask):
    index = torch.as_tensor(clipped, device=DEVICE)
    selected = {key: value[index] for key, value in pool.items()}
    ctx = prepare({**selected, "class_probabilities": p, "mask": mask}, logits, geo)
    # These are cached properties in the shipped rule; share the exact same values.
    ctx.__dict__["restored"] = restored
    ctx.__dict__["support"] = support[index]
    classes = apply_cls(ctx, "box_and_mask").cpu().numpy()
    seg = apply_seg(ctx, "image_and_box").cpu().numpy()
    return (classes, prune(cpu, clipped, ranks), confusion(seg, gt_mask))


def record_json(det):
    return {key: val.tolist() for key, val in det.items()}


@torch.inference_mode()
def collect(ids, fetch, name, *, batch=4):
    predictions = {arm: {mode: [] for mode in MODES} for arm in RECIPES}
    for arm in ("post055", "rank_hard060", "rank_soft060"):
        predictions[arm]["native"] = predictions["base"]["native"]
    stats, diagnostics, cls_truth, det_truth = [], {}, [], []
    start = time.monotonic()
    for offset in range(0, len(ids), batch):
        samples = [fetch(i) for i in range(offset, min(offset + batch, len(ids)))]
        images = torch.stack([row["image"] for row in samples]).to(DEVICE)
        gs = [row["geometry"] for row in samples]
        outputs = MODEL(images, gs)
        probability, original_cls = MODEL.heads.classification.predict(outputs["classification"], .50)
        if offset == 0:
            reference = MODEL.heads.predict(outputs, gs, class_threshold=.50, score_threshold=.05, nms_iou=.60)
        for i, row in enumerate(samples):
            geo = gs[i]
            true_det, true_mask = row["truth_detection"], row["truth_mask"]
            cls_truth.append(row["class_labels"])
            det_truth.append(true_det)
            logits = outputs["segmentation"][i]
            restored = _restored(logits, geo)
            mask = restored.argmax(0).to(torch.uint8)
            native_seg = confusion(mask.cpu().numpy(), true_mask)
            native_cls = original_cls[i].cpu().numpy()
            pool = decode_before_nms(CandidateImage(outputs["detection"], i, geo))
            cpu = to_cpu(pool)
            ctx = prepare({**pool, "class_probabilities": probability[i], "mask": mask}, logits, geo)
            support = ctx.support
            adjusted = (pool["scores"] * (.50 + .50 * (4 * support).clamp(max=1).sqrt())).cpu().numpy()
            for arm, nms in (("base", .60), ("hard055", .55), ("hard050", .50)):
                kept, scores = choose(cpu, cpu["scores"], nms)
                ndet = prune(cpu, kept, scores)
                if offset == 0 and arm == "base":
                    for field in ("boxes", "scores", "labels"):
                        np.testing.assert_array_equal(ndet[field], reference[i][field].cpu().numpy())
                    np.testing.assert_array_equal(mask.cpu().numpy(), reference[i]["mask"].cpu().numpy())
                predictions[arm]["native"].append((native_cls, ndet, native_seg))
                predictions[arm]["joint"].append(joint_record(pool, cpu, kept, adjusted[kept], probability[i],
                                                              mask, logits, geo, restored, support, true_mask))
            original_joint = predictions["base"]["joint"][-1]
            source_det = original_joint[1]
            keep, adjusted_post = choose(source_det, source_det["scores"], .55)
            post = prune(source_det, keep, adjusted_post)
            predictions["post055"]["joint"].append((original_joint[0], post, original_joint[2]))
            for arm, soft in (("rank_hard060", False), ("rank_soft060", True)):
                selected, scores = choose(cpu, adjusted, .60, floor=.05, soft=soft)
                predictions[arm]["joint"].append(joint_record(pool, cpu, selected, scores, probability[i],
                                                              mask, logits, geo, restored, support, true_mask))

            for arm in RECIPES:
                for mode in MODES:
                    det = predictions[arm][mode][-1][1]
                    stats.append({"dataset": name, "image_id": row["image_id"], "recipe": arm, "mode": mode,
                                  **case_stats(det, true_det, geo)})
            if name == "validation315" and row["image_id"] in SENTINELS:
                diagnostics[row["image_id"]] = {"truth": record_json(true_det),
                                                 "joint": {arm: record_json(predictions[arm]["joint"][-1][1])
                                                           for arm in RECIPES}}
        done = offset + len(samples)
        if done == len(ids) or (offset // batch + 1) % 32 == 0:
            print(f"{name}: {done}/{len(ids)} on all six variants ({time.monotonic()-start:.1f}s)", flush=True)
    return predictions, np.asarray(cls_truth), det_truth, stats, diagnostics


def summarize(dataset, preds, cls, det, stats, groups, ids):
    out, cache = [], {}
    lookup = {(row["recipe"], row["mode"], row["image_id"]): row for row in stats}
    for arm in RECIPES:
        for mode in MODES:
            for group, indices in groups.items():
                values = preds[arm][mode]
                key = (id(values), group)
                if key not in cache:
                    rows = [values[i] for i in indices]
                    prediction = [row[1] for row in rows]
                    gt = [det[i] for i in indices]
                    f1 = macro_f1(np.asarray([row[0] for row in rows]), cls[indices])
                    ap50, _ = detection_map(prediction, gt)
                    ap75, _ = detection_map(prediction, gt, iou_threshold=.75)
                    miou, _ = ious(sum(row[2] for row in rows))
                    cache[key] = (f1, ap50, ap75, miou)
                f1, ap50, ap75, miou = cache[key]
                subset = [lookup[(arm, mode, ids[i])] for i in indices]
                dense = [row for row in subset if row["dense"]]
                small_targets = sum(row["small_targets"] for row in subset)
                dense_targets = sum(row["targets"] for row in dense)
                boxes = [row["boxes"] for row in subset]
                shown = [row["boxes_050"] for row in subset]
                out.append({"dataset": dataset, "group": group, "recipe": arm, "mode": mode, "images": len(indices),
                            "macro_f1": f1, "mAP50": ap50, "mAP75": ap75, "mIoU": miou, "mean": (f1 + ap50 + miou)/3,
                            "boxes_mean": float(np.mean(boxes)), "boxes_p95": float(np.quantile(boxes, .95)),
                            "boxes_050_mean": float(np.mean(shown)), "boxes_050_p95": float(np.quantile(shown, .95)),
                            "images_at_cap": sum(b == 100 for b in boxes),
                            **{k: sum(row[k] for row in subset) for k in ("tp_050", "fp_050", "fn_050", "duplicate_fp_050")},
                            "small_targets": small_targets, "small_matched": sum(row["small_matched"] for row in subset),
                            "dense_targets": dense_targets, "dense_matched": sum(row["matched_all"] for row in dense)})
    return out


def assess(dataset, rows):
    reference = json.loads((ROOT / "outputs/combo3_ep27_分割优化/summary.json").read_text(encoding="utf-8"))[dataset]
    expected = {r["mode"]: r for r in reference if r["recipe"] == "ep27"}
    for row in rows:
        if row["recipe"] == "base" and row["group"] == "all":
            diff = max(abs(row[key]-expected[row["mode"]][key]) for key in KEYS)
            assert diff <= .001, (dataset, row["mode"], diff)


def locked_selection(rows):
    group = {name: {r["recipe"]: r for r in rows if r["group"] == name and r["mode"] == "joint"}
             for name in ("development", "verification")}
    dev, hold = group["development"], group["verification"]
    order = sorted((arm for arm in RECIPES if arm != "base"),
                   key=lambda a: (-dev[a]["mean"], dev[a]["duplicate_fp_050"]))
    accepted = [a for a in order if hold[a]["mean"] > hold["base"]["mean"]
                and hold[a]["duplicate_fp_050"] < hold["base"]["duplicate_fp_050"]]
    return {"dev_order": order, "verification_pass": accepted, "selected_before_test": accepted[0] if accepted else None}


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "summary.json").exists():
        raise FileExistsError("Already completed")
    _, ids = split_ids(DATASET)
    test_ids = (DATASET / "split_test.txt").read_text(encoding="utf-8-sig").split()
    partition = json.loads((ROOT / "outputs/INIT-KD_ep29_提交分优化/results.json").read_text(encoding="utf-8"))
    dev, hold = (set(partition[k]) for k in ("dev_ids", "hold_ids"))
    assert len(set(ids)) == 315 and len(set(test_ids)) == 700 and not set(ids)&set(test_ids)
    assert (len(dev),len(hold)) == (157,158) and dev | hold == set(ids) and not dev & hold
    params = {"checkpoint_sha256": SHA256, "canvas": 512, "precision": "FP32", "raw_score": .05,
              "cap": 100, "topk_per_level": 1000, "box_mask_alpha": .50, "configs": RECIPES,
              "hard055": {"pre_nms": .55}, "hard050": {"pre_nms": .50},
              "post055": {"pre_nms": .60, "post_nms": .55},
              "rank_hard060": {"pre_mask": True, "hard": .60, "quality_floor": .05},
              "rank_soft060": {"pre_mask": True, "linear_soft": .60, "quality_floor": .05}}
    write_json(OUT/"locked_configurations.json", params)
    val = VOCMultiTask(str(DATASET), ids, train=False, canvas=512, with_original=True)

    def fetch_val(i):
        item = val[i]
        return {**item,"class_labels":item["class_labels"].numpy(),"truth_mask":item["original_mask"].numpy(),
                "truth_detection":{"boxes":item["original_boxes"].numpy(),"labels":item["original_labels"].numpy()}}

    v, cls, det, vv, examples = collect(ids, fetch_val, "validation315")
    groups = {"all": list(range(315)), "development": [i for i,k in enumerate(ids) if k in dev],
              "verification": [i for i,k in enumerate(ids) if k in hold]}
    validation = summarize("validation315", v, cls, det, vv, groups, ids)
    assess("validation", validation)
    del v, cls, det
    choice = locked_selection(validation)
    write_json(OUT/"before_700.json",choice)
    write_json(OUT/"example_boxes.json",examples)
    write_csv(OUT/"validation.csv",validation)
    write_csv(OUT/"validation_per_image.csv",vv)
    print("315 baseline verified and six dev/verification scores frozen.", flush=True)

    path = COURSE / "VOC700训练集.zip"
    with zipfile.ZipFile(path) as source:
        assert source.read("split_test.txt").decode("utf-8-sig").split() == test_ids
    labels, targets, masks = read_test_truth(path,test_ids)

    def fetch_test(i):
        image, geo = test_image(DATASET,test_ids[i])
        return {"image":image,"geometry":geo,"image_id":test_ids[i],"class_labels":labels[i],
                "truth_detection":targets[i],"truth_mask":masks[i]}

    t, cls, det, tt, _ = collect(test_ids,fetch_test,"test700")
    test = summarize("test700",t,cls,det,tt,{"all":list(range(700))},test_ids)
    assess("test",test)
    write_csv(OUT/"test.csv",test)
    write_csv(OUT/"test_per_image.csv",tt)
    write_csv(OUT/"comparison.csv",validation+test)
    write_json(OUT/"summary.json", {"configuration":params, "selection_before_test":choice,
                                  "validation":[row for row in validation if row["group"]=="all"],
                                  "test":test})
    print(f"Verified both baseline references, all six comparisons saved to {OUT}",flush=True)


if __name__ == "__main__":
    main()
