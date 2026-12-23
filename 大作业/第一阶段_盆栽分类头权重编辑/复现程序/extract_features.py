"""Cache the true inputs of the original epoch-21 VOC image classifier in FP32."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


EXPECTED_SHA256 = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline(code, weights, data):
    sys.path[:0] = [str(code.resolve()), str((code / "vendor").resolve())]
    import torch
    from backbone import build_backbone
    from data import split_ids
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads, VOC_CLASSES

    if not torch.cuda.is_available():
        raise RuntimeError("The experiment needs a Cloud Studio CUDA device")
    if sha256(weights) != EXPECTED_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from the exported epoch-21 model")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    if ckpt["epoch"] != 20:
        raise ValueError("Expected zero-based epoch 20")
    cfg = ckpt["args"]
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(ckpt["model"], strict=True)
    train_ids, val_ids = split_ids(data, cfg["seed"], cfg["train_ratio"])
    if (len(train_ids), len(val_ids), len(set(train_ids + val_ids))) != (1258, 315, 1573):
        raise ValueError("Unexpected baseline dataset split")
    return model.cuda().float().eval(), cfg, list(VOC_CLASSES), train_ids, val_ids


def loader_for(data, ids, cfg, batch=8):
    from data import VOCMultiTask, collate
    from torch.utils.data import DataLoader
    ds = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"], with_original=True)
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0,
                      pin_memory=True, collate_fn=collate)


def small_plant(item, c):
    if int(item["class_labels"][c]) != 1:
        return False
    boxes = item["original_boxes"][item["original_labels"] == c + 1]
    if not len(boxes):
        raise ValueError(f'No ground-truth plant box: {item["image_id"]}')
    h, w = item["original_size"]
    max_area = (boxes[:, 2:] - boxes[:, :2]).prod(1).max().item()
    return max_area < 0.05 * h * w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "weights", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Prior FP32 review directory")
    args = parser.parse_args()
    reference = args.reference or (args.code.parent / "results_epoch21")
    import torch
    model, cfg, names, train_ids, val_ids = load_baseline(args.code, args.weights, args.data)
    import timm
    from metrics import macro_f1

    c = names.index("pottedplant")
    if c != 15:
        raise ValueError("Unexpected pottedplant class index")
    layer = model.heads.classification.classifier
    all_features, all_logits, all_labels, seen, small = [], [], [], [], []

    def save_input(_layer, inputs):
        all_features.append(inputs[0].detach().cpu().numpy())

    hook = layer.register_forward_pre_hook(save_input)
    try:
        with torch.inference_mode():
            for partition, ids in (("train", train_ids), ("validation", val_ids)):
                for step, (images, targets, geometry, items) in enumerate(loader_for(args.data, ids, cfg), 1):
                    c5 = model.backbone(images.cuda(non_blocking=True))[-1]
                    logits = model.heads.classification(c5, geometry)
                    all_logits.append(logits.cpu().numpy())
                    all_labels.extend(t["class_labels"].numpy() for t in targets)
                    seen.extend(item["image_id"] for item in items)
                    small.extend(small_plant(item, c) for item in items)
                    if step % 25 == 0:
                        print(f"{partition} {min(step * 8, len(ids))}/{len(ids)}", flush=True)
    finally:
        hook.remove()

    if seen != train_ids + val_ids:
        raise RuntimeError("Extracted IDs do not match split order")
    X, logits, labels = np.concatenate(all_features), np.concatenate(all_logits), np.stack(all_labels)
    W, b = layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy()
    is_val = np.arange(len(seen)) >= len(train_ids)
    small = np.asarray(small, dtype=bool)
    if X.shape != (1573, 1024) or logits.shape != labels.shape or labels.shape != (1573, 20):
        raise ValueError(f"Unexpected cache shapes: {X.shape}, {logits.shape}, {labels.shape}")
    if X.dtype != np.float32 or logits.dtype != np.float32 or not np.isfinite(X).all() or not np.isfinite(logits).all():
        raise ValueError("Expected finite fp32 classifier inputs and logits")
    # Compare to an independent CPU double-precision readout before releasing the cache.
    reconstruction = X.astype(np.float64) @ W.astype(np.float64).T + b.astype(np.float64)
    max_logit_error = float(np.max(np.abs(reconstruction - logits)))
    np.testing.assert_allclose(reconstruction, logits, rtol=2e-5, atol=1e-4)
    val_probs = torch.from_numpy(logits[is_val]).sigmoid().numpy()
    val_labels = labels[is_val]
    y = val_labels[:, c]
    positive_guess = val_probs[:, c] >= .5
    tp, fn, fp = (int(np.sum(mask)) for mask in
                  ((y == 1) & positive_guess, (y == 1) & ~positive_guess, (y == -1) & positive_guess))
    f1 = macro_f1(val_probs, val_labels)
    ref_rows = [json.loads(row) for row in (reference / "per_image.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["image_id"] for r in ref_rows] != val_ids:
        raise ValueError("Validation IDs differ from original FP32 review")
    reference_probs = np.array([[r["classification"]["probabilities"][name] for name in names] for r in ref_rows])
    archived_err = float(np.max(np.abs(reference_probs - val_probs)))
    np.testing.assert_allclose(val_probs, reference_probs, rtol=1e-4, atol=1e-4)
    if (tp, fn, fp) != (13, 13, 4) or abs(f1 - .8761408097351765) > 1e-10:
        raise ValueError(f"Baseline score mismatch: TP={tp}, FN={fn}, FP={fp}, macro F1={f1}")
    groups = []
    for mask in (~is_val, is_val):
        groups.append([int(np.sum(labels[mask, c] == 1)), int(np.sum(small[mask]))])
    if groups != [[55, 15], [26, 12]]:
        raise ValueError(f"Unexpected plant sizes/labels: {groups}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".partial.npz")
    np.savez_compressed(temp, X=X, labels=labels, ids=np.asarray(seen), logits=logits,
                        is_val=is_val, small=small, W=W, b=b, names=np.asarray(names),
                        checkpoint_sha256=np.asarray(EXPECTED_SHA256))
    temp.replace(args.out)
    report = {"trained_epoch": 21, "checkpoint_sha256": EXPECTED_SHA256, "cache_sha256": sha256(args.out),
              "class_idx": c, "training_images": len(train_ids), "validation_images": len(val_ids),
              "training_plant_positive_small": groups[0], "validation_plant_positive_small": groups[1],
              "feature_module": "heads.classification.classifier (forward pre-hook)",
              "precision": "FP32", "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "timm": timm.__version__, "val_batch": 8, "max_reconstructed_logit_abs_error": max_logit_error,
              "max_archived_probability_abs_error": archived_err,
              "baseline": {"TP": tp, "FN": fn, "FP": fp, "macro_f1": f1}}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
