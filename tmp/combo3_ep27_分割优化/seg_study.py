"""Paired VOC segmentation study from the final combo3 checkpoint."""
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from run_combo3 import SHA256, load_model, read_test_truth, test_image
from seg_methods import FOCUS_IDS, crop_window, local_mask_gate, lovasz_on_canvas, prepare_seg_view
from train_heads import _plan
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import detection_map, macro_f1
from voc_kd_inputs.overall_rules import _restored, apply_cls, prepare
from voc_kd_inputs.voc_heads import VOC_CLASSES


ROOT = globals().get("ROOT", Path(__file__).resolve().parents[2])
COURSE = globals().get("COURSE", Path(r"大作业"))
ARCHIVE = globals().get("ARCHIVE", Path(r"大作业/最终交付.zip"))
DATASET = COURSE / "VOCdataset"
OUT = ROOT / "outputs" / "combo3_ep27_分割优化"
TEMP = ROOT / "tmp" / "combo3_ep27_分割优化"
PARTITION = ROOT / "outputs" / "INIT-KD_ep29_提交分优化" / "results.json"
REFERENCE = ROOT / "outputs" / "combo3_ep27_改进实验" / "test" / "metrics.json"
DEVICE = torch.device("cuda")
CANVAS = 512
EPOCHS = 6
EFFECTIVE_BATCH = 8
SEED = 42
OPTIMIZER = {"lr": 5e-5, "weight_decay": .01}
DET_ALPHA = .50
LOVASZ_WEIGHT = .20
FIXED = ("ep27", "native_mask", "image_prior", "box_boost", "local_gate")
TRAINED = ("ce", "ce_lovasz", "ce_lovasz_crop")
RECIPES = (*FIXED, *TRAINED)
MODES = ("native", "joint")
LABEL_NAMES = ("background", *VOC_CLASSES)
DIAG_IDS = (5, 9, 11, 16, 18, 19, 20)
SCORE_KEYS = ("macro_f1", "mAP50", "mIoU", "mean")


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    pending = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with pending.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def save_state(path, state):
    pending = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, pending)
    pending.replace(path)


def cpu_state(head):
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}


def lock_config():
    return {
        "checkpoint_sha256": SHA256, "starting_epoch": 27, "canvas": CANVAS, "seed": SEED,
        "recipes": RECIPES, "segmentation_training_epochs": EPOCHS,
        "effective_batch": EFFECTIVE_BATCH, "optimizer": OPTIMIZER, "gradient_clip": 5.,
        "frozen": ["shared_backbone", "classification_head", "detection_head"],
        "losses": {"ce": "CE", "ce_lovasz": "CE + 0.20 Lovasz present classes",
                   "ce_lovasz_crop": "CE + 0.20 Lovasz present classes"},
        "crop_probability_among_eligible": .75, "crop_classes": [LABEL_NAMES[c] for c in FOCUS_IDS],
        "posterior": {"detection_mask_support_alpha": DET_ALPHA, "image_penalty": .75, "box_boost": .80,
                      "local_gate": {"classes": [LABEL_NAMES[c] for c in FOCUS_IDS],
                                     "max_background_margin": .20, "local_mask_radius_at_input": 4,
                                     "same_class_box_score_at_least": .50}},
    }


def training_crop_windows(train_ids):
    result = {}
    for image_id in train_ids:
        path = DATASET / "trainval" / "trainval_segmentations" / f"{image_id}.png"
        with Image.open(path) as mask:
            window = crop_window(np.asarray(mask, dtype=np.uint8))
        if window:
            result[image_id] = window
    print(f"Eligible contextual crops in the training split: {len(result)}/{len(train_ids)}", flush=True)
    return result


def choose_crop(image_id, epoch, windows):
    choice = hashlib.sha256(f"ep27-seg-crop/{SEED}/{epoch}/{image_id}".encode()).digest()[0]
    return windows.get(image_id) if choice < 192 else None


def training_view(image_id, flip, window):
    base = DATASET / "trainval"
    with Image.open(base / "trainval_images" / f"{image_id}.jpg") as src:
        image = src.convert("RGB")
    with Image.open(base / "trainval_segmentations" / f"{image_id}.png") as mask:
        normal = prepare_seg_view(image, mask, flipped=flip, size=CANVAS)
        crop = prepare_seg_view(image.crop(window), mask.crop(window), flipped=flip, size=CANVAS) if window else None
    return normal, crop


def stack_views(views):
    image, labels, geometry = zip(*views, strict=True)
    return torch.stack(image).to(DEVICE), torch.stack(labels).to(DEVICE), geometry


def train_one_epoch(model, heads, optimizers, ids, windows, epoch, physical):
    for head in heads.values():
        head.train()
    order = _plan(ids, epoch)
    totals = {name: torch.zeros(3, device=DEVICE) for name in TRAINED}
    cropped = 0
    started = time.monotonic()
    for offset in range(0, len(order), EFFECTIVE_BATCH):
        examples = order[offset:offset + EFFECTIVE_BATCH]
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(examples), physical):
            batch = examples[start:start + physical]
            views = [training_view(ids[i], flip, choose_crop(ids[i], epoch, windows)) for i, flip in batch]
            normal, augmented = zip(*views, strict=True)
            images, masks, geometry = stack_views(normal)
            changed = [i for i, sample in enumerate(augmented) if sample]
            cropped += len(changed)
            with torch.no_grad():
                features = model.backbone(images)
                if changed:
                    windows_images, window_masks, window_geo = stack_views([augmented[i] for i in changed])
                    region = model.backbone(windows_images)
                    rows = torch.tensor(changed, device=DEVICE)
                    crop_feat = [feat.index_copy(0, rows, patch) for feat, patch in zip(features, region, strict=True)]
                    crop_masks = masks.index_copy(0, rows, window_masks)
                    crop_geo = list(geometry)
                    for i, geo in zip(changed, window_geo, strict=True):
                        crop_geo[i] = geo
                else:
                    crop_feat, crop_masks, crop_geo = features, masks, geometry
            for name in TRAINED:
                feat, labels, geos = (crop_feat, crop_masks, crop_geo) if name == "ce_lovasz_crop" else (features, masks, geometry)
                head = heads[name]
                logits = head(feat)
                ce = head.loss(logits, labels, geos)
                region_loss = ce.new_zeros(()) if name == "ce" else lovasz_on_canvas(logits, labels, geos)
                loss = ce + LOVASZ_WEIGHT * region_loss
                (loss * len(batch) / len(examples)).backward()
                totals[name] += torch.stack((loss.detach(), ce.detach(), region_loss.detach())) * len(batch)
                del logits, ce, region_loss, loss
        for name, head in heads.items():
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            optimizers[name].step()
        if (offset // EFFECTIVE_BATCH + 1) % 50 == 0:
            print(f"epoch {epoch}/{EPOCHS}: {offset + len(examples)}/{len(order)} images, "
                  f"{cropped} crop views ({time.monotonic() - started:.1f}s)", flush=True)
    return {name: (totals[name] / len(ids)).cpu().tolist() for name in TRAINED}, cropped, time.monotonic() - started


def confusion(guess, target):
    valid = target != 255
    keys = 21 * target[valid].astype(np.int32) + guess[valid]
    return np.bincount(keys, minlength=21 * 21).reshape((21, 21))


def ious(mat):
    tp = np.diag(mat)
    union = mat.sum(axis=0) + mat.sum(axis=1) - tp
    per_class = np.divide(tp, union, out=np.zeros(len(tp)), where=union > 0)
    return float(per_class[union > 0].mean()), per_class


@torch.inference_mode()
def training_dev(model, heads, dataset, indices, *, batch=4):
    for head in heads.values():
        head.eval()
    result = {name: np.zeros((21, 21), dtype=np.int64) for name in heads}
    for offset in range(0, len(indices), batch):
        rows = [dataset[i] for i in indices[offset:offset + batch]]
        images = torch.stack([row["image"] for row in rows]).to(DEVICE)
        geometry = [row["geometry"] for row in rows]
        features = model.backbone(images)
        for name, head in heads.items():
            masks = head.predict(head(features), geometry)
            for predicted, row in zip(masks, rows, strict=True):
                result[name] += confusion(predicted.cpu().numpy(), row["original_mask"].numpy())
    return {name: ious(mat) for name, mat in result.items()}


def train_heads(model, train_ids, dataset, dev):
    heads = {name: copy.deepcopy(model.heads.segmentation).train().requires_grad_(True) for name in TRAINED}
    optimizers = {key: torch.optim.AdamW(value.parameters(), **OPTIMIZER) for key, value in heads.items()}
    windows = training_crop_windows(train_ids)
    state_path = TEMP / "resume_train.pth"
    history = []
    physical = 4
    start = 1
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["checkpoint_sha256"] != SHA256 or saved["train_ids"] != train_ids or saved["epochs"] != EPOCHS:
            raise ValueError("Training resume file is for a different experiment")
        for name in TRAINED:
            heads[name].load_state_dict(saved["heads"][name], strict=True)
            optimizers[name].load_state_dict(saved["optimizers"][name])
        history, physical, start = saved["history"], saved["physical"], saved["epoch"] + 1
        print(f"Resuming complete epochs through {start - 1}", flush=True)
    else:
        sample = dataset[dev[0]]
        with torch.inference_mode():
            features = model.backbone(sample["image"][None].to(DEVICE))
            before = model.heads.segmentation(features)
            for name, head in heads.items():
                torch.testing.assert_close(head(features), before, rtol=0, atol=0)

    for epoch in range(start, EPOCHS + 1):
        initial = {name: cpu_state(head) for name, head in heads.items()}
        initial_opt = copy.deepcopy({name: opt.state_dict() for name, opt in optimizers.items()})
        while True:
            try:
                losses, cropped, elapsed = train_one_epoch(model, heads, optimizers, train_ids, windows, epoch, physical)
                break
            except torch.cuda.OutOfMemoryError as error:
                if physical == 1:
                    raise
                error.__traceback__ = None
            physical //= 2
            for name in TRAINED:
                optimizers[name].zero_grad(set_to_none=True)
                heads[name].load_state_dict(initial[name], strict=True)
                optimizers[name].load_state_dict(initial_opt[name])
            torch.cuda.empty_cache()
            print(f"Recovering epoch {epoch}: physical batch {physical}, effective batch {EFFECTIVE_BATCH}", flush=True)
        del initial, initial_opt
        print(f"Epoch {epoch} training done; measuring fixed development diagnostics.", flush=True)
        dev_metrics = training_dev(model, heads, dataset, dev)
        for name in TRAINED:
            mean, per_class = dev_metrics[name]
            total, ce, lovasz = losses[name]
            row = {"recipe": name, "epoch": epoch, "train_loss": total, "train_ce": ce,
                   "train_lovasz": lovasz, "dev_native_mIoU": mean,
                   **{f"dev_native_{LABEL_NAMES[c]}_IoU": float(per_class[c]) for c in FOCUS_IDS},
                   "crop_views": cropped if name.endswith("_crop") else 0,
                   "physical_batch": physical, "elapsed_shared_train_seconds": elapsed}
            history.append(row)
            print(f"{name} e{epoch}: loss {total:.5f}; dev native mIoU {mean:.5f}; crop views {row['crop_views']}", flush=True)
        write_csv(OUT / "training.csv", history)
        save_state(state_path, {"checkpoint_sha256": SHA256, "train_ids": train_ids, "epochs": EPOCHS,
                                "epoch": epoch, "physical": physical, "history": history,
                                "heads": {name: cpu_state(head) for name, head in heads.items()},
                                "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()}})
    for name in TRAINED:
        save_state(OUT / f"{name}_head.pth", {"starting_sha256": SHA256, "starting_epoch": 27,
                                            "segmentation_epochs": EPOCHS, "recipe": name,
                                            "head": cpu_state(heads[name])})
    return heads


def pixel_regions(target):
    radius = max(1, round(4 * max(target.shape) / CANVAS))
    result = {}
    for c in np.intersect1d(np.unique(target), DIAG_IDS):
        # Flattened indices reuse the same ground-truth interior in all variants.
        fg = target == c
        interior = np.asarray(Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * radius + 1))) > 0
        result[int(c)] = np.flatnonzero(interior)
    return result


class Accumulator:
    def __init__(self):
        self.records = []
        self.matrices = []
        self.interior_fn = []

    def add(self, present, detection, mask, target, interior):
        pred = mask.detach().cpu().numpy()
        self.records.append((present, detection))
        self.matrices.append(confusion(pred, target))
        self.interior_fn.append({c: (int(np.sum(pred.ravel()[idx] != c)), len(idx)) for c, idx in interior.items()})


def cpu_det(item, re_score=None):
    return {"boxes": item["boxes"].cpu().numpy(), "labels": item["labels"].cpu().numpy(),
            "scores": (item["scores"] if re_score is None else re_score).cpu().numpy()}


def mask_outputs(logits, geo, probabilities, det, *, fixed):
    """Same original-size logits feed all four fixed-weight mask ablations."""
    restored = _restored(logits, geo)
    native = restored.argmax(0).to(torch.uint8)
    info = {"class_probabilities": probabilities, "mask": native, **det}
    ctx = prepare(info, logits, geo)
    penalty = .75 * ctx.image_penalty
    boost = ctx.box_boost
    adjusted = restored.clone()
    adjusted[1:] -= penalty[:, None, None]
    prior_only = adjusted.argmax(0).to(torch.uint8) if fixed else None
    adjusted += .8 * boost
    current = adjusted.argmax(0).to(torch.uint8)
    detector = det["scores"] * ((1 - DET_ALPHA) + DET_ALPHA * (4 * ctx.support).clamp(max=1).sqrt())
    classes = apply_cls(ctx, "box_and_mask")
    values = {"ep27": current}
    if fixed:
        values["native_mask"] = native
        values["image_prior"] = prior_only
        values["box_boost"] = (restored + .8 * boost).argmax(0).to(torch.uint8)
        radius = max(1, round(4 * max(native.shape) / CANVAS))
        values["local_gate"] = local_mask_gate(adjusted, native, penalty, boost, radius=radius)
    return native, values, classes.cpu().numpy(), cpu_det(det, detector)


def same(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@torch.inference_mode()
def evaluate_splits(model, trained, ids, fetch, name, *, save_masks=False, batch=4):
    for head in trained.values():
        head.eval()
    arms = {"ep27": model.heads.segmentation, **trained}
    output = {recipe: {mode: Accumulator() for mode in MODES} for recipe in RECIPES}
    # Postprocessing variants use the exact same native results from the same pass.
    for recipe in FIXED[1:]:
        output[recipe]["native"] = output["ep27"]["native"]
    classification, detections = [], []
    if save_masks:
        for recipe in RECIPES:
            for mode in ("native", "joint") if recipe in arms else ("joint",):
                (OUT / "test_masks" / recipe / mode).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for offset in range(0, len(ids), batch):
        rows = [fetch(i) for i in range(offset, min(offset + batch, len(ids)))]
        images = torch.stack([row["image"] for row in rows]).to(DEVICE)
        geom = [row["geometry"] for row in rows]
        features = model.backbone(images)
        class_head = model.heads.classification
        det_head = model.heads.detection
        p, present = class_head.predict(class_head(features[-1], geom), .50)
        det = det_head.predict(det_head(features), geom, score_threshold=.05, nms_iou=.60)
        logits = {arm: head(features) for arm, head in arms.items()}
        if offset == 0:
            base_outputs = model(images, geom)
            reference = model.heads.predict(base_outputs, geom, class_threshold=.5, score_threshold=.05, nms_iou=.60)
        for idx, row in enumerate(rows):
            truth_mask = row["truth_mask"]
            interior = pixel_regions(truth_mask)
            classification.append(row["class_labels"])
            detections.append(row["truth_detection"])
            ndet = cpu_det(det[idx])
            native_class = present[idx].cpu().numpy()
            for arm, values in logits.items():
                original, joined, joint_cls, joint_det = mask_outputs(
                    values[idx], geom[idx], p[idx], det[idx], fixed=arm == "ep27",
                )
                output[arm]["native"].add(native_class, ndet, original, truth_mask, interior)
                if arm == "ep27":
                    for choice, mask in joined.items():
                        output[choice]["joint"].add(joint_cls, joint_det, mask, truth_mask, interior)
                else:
                    output[arm]["joint"].add(joint_cls, joint_det, joined["ep27"], truth_mask, interior)
                if save_masks:
                    # Preserve paired masks for training candidates and each postprocessing mode.
                    available = joined.items() if arm == "ep27" else ((arm, joined["ep27"]),)
                    for recipe, mask in available:
                        folder = OUT / "test_masks" / recipe / "joint"
                        Image.fromarray(mask.cpu().numpy()).save(folder / f"{row['image_id']}.png")
                    folder = OUT / "test_masks" / arm / "native"
                    Image.fromarray(original.cpu().numpy()).save(folder / f"{row['image_id']}.png")
            if offset == 0:
                # The optimized loop must match the shipped model at its normal entry points.
                stock = reference[idx]
                base_logits = base_outputs["segmentation"][idx]
                native, masks, cls_joined, final_det = mask_outputs(logits["ep27"][idx], geom[idx], p[idx], det[idx], fixed=True)
                same(native, stock["mask"])
                same(present[idx], stock["class_present"])
                for key in ("boxes", "labels", "scores"):
                    same(det[idx][key], stock[key])
                ref_native = prepare(stock, base_logits, geom[idx])
                fixed = ref_native.restored.clone()
                fixed[1:] -= .75 * ref_native.image_penalty[:, None, None]
                fixed += .8 * ref_native.box_boost
                same(masks["ep27"], fixed.argmax(0).to(torch.uint8))
                np.testing.assert_array_equal(cls_joined, apply_cls(ref_native, "box_and_mask").cpu().numpy())
                same(torch.from_numpy(final_det["scores"]), (stock["scores"] * (.50 + .50 * (4 * ref_native.support).clamp(max=1).sqrt())).cpu())
        count = offset + len(rows)
        if offset == 0 or count == len(ids) or (offset // batch) % 32 == 31:
            print(f"{name} all eight recipes: {count}/{len(ids)} ({time.monotonic()-started:.1f}s)", flush=True)
    return output, np.array(classification), detections


def summarize(dataset, outputs, truth_cls, truth_det, groups):
    overall, per_class = [], []
    identity_metrics = {}
    for recipe in RECIPES:
        for mode in MODES:
            acc = outputs[recipe][mode]
            for group, indices in groups.items():
                cache_key = (id(acc), group)
                if cache_key not in identity_metrics:
                    mat = sum(acc.matrices[i] for i in indices)
                    mean_iou, class_iou = ious(mat)
                    predictions = [acc.records[i] for i in indices]
                    f1 = macro_f1(np.array([p[0] for p in predictions]), truth_cls[indices])
                    ap, _ = detection_map([p[1] for p in predictions], [truth_det[i] for i in indices])
                    identity_metrics[cache_key] = mat, mean_iou, class_iou, f1, ap
                mat, mean_iou, class_iou, f1, ap = identity_metrics[cache_key]
                overall.append({"dataset": dataset, "group": group, "recipe": recipe, "mode": mode,
                                "images": len(indices), "macro_f1": f1, "mAP50": ap, "mIoU": mean_iou,
                                "mean": (f1 + ap + mean_iou) / 3})
                for c, label in enumerate(LABEL_NAMES):
                    tp = int(mat[c, c])
                    fn = int(mat[c].sum()) - tp
                    fp = int(mat[:, c].sum()) - tp
                    entries = [acc.interior_fn[i].get(c, (0, 0)) for i in indices] if c in DIAG_IDS else []
                    missed = sum(e[0] for e in entries)
                    support = sum(e[1] for e in entries)
                    per_class.append({"dataset": dataset, "group": group, "recipe": recipe, "mode": mode,
                                      "class": label, "IoU": float(class_iou[c]), "tp_pixels": tp, "fn_pixels": fn,
                                      "fp_pixels": fp, "fn_to_background": int(mat[c, 0]) if c else 0,
                                      "fn_to_sofa": int(mat[c, 18]) if c != 18 else 0,
                                      "interior_pixels": support if c in DIAG_IDS else "",
                                      "interior_fn": missed if c in DIAG_IDS else "",
                                      "interior_fn_rate": missed / support if support else ""})
    return overall, per_class


def check_reference(rows):
    published = json.loads(REFERENCE.read_text(encoding="utf-8"))["test"]
    records = {r["mode"]: r for r in rows if r["recipe"] == "ep27" and r["group"] == "all"}
    for mode in MODES:
        delta = max(abs(records[mode][key] - published[mode][key]) for key in SCORE_KEYS)
        if delta > .001:
            raise ValueError(f"{mode} prior 700 baseline not reproduced within 0.001: {delta}")
    return records


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "summary.json").exists():
        raise FileExistsError("The study already has a verified summary")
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
    # Keep the existing 157/158 division for diagnosis. Full catchment is scored for every recipe.
    part = json.loads(PARTITION.read_text(encoding="utf-8"))
    dev_set, hold_set = set(part["dev_ids"]), set(part["hold_ids"])
    test_ids = (DATASET / "split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(train_ids)) == 1258 and len(set(val_ids)) == 315 and len(set(test_ids)) == 700
    assert not (set(train_ids) & set(val_ids) or set(train_ids + val_ids) & set(test_ids))
    assert len(dev_set) == 157 and len(hold_set) == 158 and not (dev_set & hold_set) and dev_set | hold_set == set(val_ids)
    dev = [i for i, image_id in enumerate(val_ids) if image_id in dev_set]
    hold = [i for i, image_id in enumerate(val_ids) if image_id in hold_set]
    dataset = VOCMultiTask(str(DATASET), val_ids, train=False, canvas=CANVAS, with_original=True)
    # Verify the segmentation-only loader's uncropped inputs agree with the course.
    check_id = train_ids[0]
    stock = VOCMultiTask(str(DATASET), [check_id], train=False, canvas=CANVAS)[0]
    (rgb, labels, geo), _ = training_view(check_id, False, None)
    same(rgb, stock["image"])
    same(labels, stock["mask"])
    assert geo == stock["geometry"]
    write_json(OUT / "locked_configurations.json", lock_config())
    heads = train_heads(model, train_ids, dataset, dev)
    print("All three segmentation heads locked after the same six epochs.", flush=True)

    def fetch_val(i):
        row = dataset[i]
        row["class_labels"] = row["class_labels"].numpy()
        row["truth_detection"] = {"boxes": row["original_boxes"].numpy(), "labels": row["original_labels"].numpy()}
        row["truth_mask"] = row["original_mask"].numpy()
        return row

    val, labels, objects = evaluate_splits(model, heads, val_ids, fetch_val, "315 validation")
    table, classes = summarize("validation315", val, labels, objects,
                               {"all": list(range(315)), "development": dev, "verification": hold})
    del val, labels, objects
    write_csv(OUT / "validation.csv", table)
    write_csv(OUT / "validation_per_class.csv", classes)
    comparisons = [r for r in table if r["group"] == "verification" and r["mode"] == "joint"]
    previous = next(r for r in comparisons if r["recipe"] == "ep27")
    # The 700 split is measured for all recipes regardless of this diagnosis.
    verifiable = [r for r in comparisons if r["recipe"] != "ep27" and r["mIoU"] > previous["mIoU"] and r["mean"] >= previous["mean"]]
    ranked = [r["recipe"] for r in sorted(verifiable, key=lambda row: (-row["mIoU"], -row["mean"], RECIPES.index(row["recipe"])))]
    write_json(OUT / "before_700.json", {"validation_recipe_order": ranked, "measured_on_700": RECIPES})
    print(f"315 results saved; evaluating all locked configurations on 700. Verification shortlist: {ranked}", flush=True)

    labels_path = COURSE / "VOC700训练集.zip"
    import zipfile
    with zipfile.ZipFile(labels_path) as source:
        assert source.read("split_test.txt").decode("utf-8-sig").split() == test_ids
    cls_truth, det_truth, masks = read_test_truth(labels_path, test_ids)

    def fetch_test(i):
        image, geo = test_image(DATASET, test_ids[i])
        return {"image": image, "geometry": geo, "image_id": test_ids[i],
                "class_labels": cls_truth[i], "truth_detection": det_truth[i], "truth_mask": masks[i]}

    predictions, labels, objects = evaluate_splits(model, heads, test_ids, fetch_test, "700 test")
    test, test_classes = summarize("test700", predictions, labels, objects, {"all": list(range(700))})
    write_csv(OUT / "test.csv", test)
    write_csv(OUT / "test_per_class.csv", test_classes)
    check_reference(test)
    write_csv(OUT / "comparison.csv", table + test)
    write_csv(OUT / "per_class.csv", classes + test_classes)
    write_json(OUT / "summary.json", {
        "checkpoint_sha256": SHA256, "epochs_per_trained_recipe": EPOCHS,
        "splits": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "postprocessor_uses_unchanged_native_class_scores_and_detection_boxes": True,
        "verification_shortlist_prior_to_700": ranked,
        "validation": [row for row in table if row["group"] == "all"],
        "test": test,
    })
    print(f"All locked configurations evaluated on both data splits. Outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
