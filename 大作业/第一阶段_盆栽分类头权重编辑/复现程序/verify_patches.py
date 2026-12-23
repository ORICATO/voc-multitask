"""Install each frozen edit and compare genuine multitask outputs on all 315 images."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_features import EXPECTED_SHA256, load_baseline, loader_for, sha256


PARAMS = ("heads.classification.classifier.weight", "heads.classification.classifier.bias")
METHODS = ("C", "D", "E")


def protected_hash(model, c):
    """Include all parameters and buffers, apart from the one allowed linear row."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        arr = value.detach().cpu().contiguous().numpy()
        if name in PARAMS:
            arr = np.delete(arr, c, axis=0)
        digest.update(name.encode("utf-8"))
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def load_edits(patchpath, layer, c):
    import torch
    w0 = layer.weight[c].detach().cpu().numpy().astype(np.float64)
    b0 = layer.bias[c].detach().cpu().numpy().astype(np.float64)
    states = {"A": (layer.weight[c].detach().clone(), layer.bias[c].detach().clone())}
    norms = {}
    with np.load(patchpath, allow_pickle=False) as patch:
        for method in METHODS:
            dw = np.array(patch[method + "_dw"], dtype=np.float64)
            db = np.array(patch[method + "_db"], dtype=np.float64)
            if dw.shape != w0.shape or db.size != 1 or not np.isfinite(dw).all() or not np.isfinite(db).all():
                raise ValueError(f"{method} has a missing or invalid parameter update")
            w = torch.from_numpy((w0 + dw).astype(np.float32)).to(layer.weight.device)
            b = torch.tensor(float(b0) + db.item(), dtype=torch.float32, device=layer.bias.device)
            if not torch.isfinite(w).all() or not torch.isfinite(b):
                raise ValueError(f"{method} would install non-finite parameters")
            states[method] = (w, b)
            norms[method] = {"weight_delta_l2": float(np.linalg.norm(dw)), "bias_delta": db.item(),
                             "actual_changed_weight_elements": int(torch.count_nonzero(w != states["A"][0]).item()),
                             "actual_changed_bias_elements": int((b != states["A"][1]).item())}
    return states, norms


def install_row(layer, c, state):
    w, b = state
    layer.weight[c].copy_(w)
    layer.bias[c].copy_(b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "weights", "data", "patches", "per-image", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    import torch

    model, cfg, names, _, ids = load_baseline(args.code, args.weights, args.data)
    with args.per_image.open(encoding="utf-8-sig", newline="") as src:
        refs_list = list(csv.DictReader(src))
    expected = {r["image_id"]: r for r in refs_list}
    if len(refs_list) != len(ids) or set(expected) != set(ids):
        raise ValueError("The per-image reference does not contain exactly the 315 validation IDs")

    c = names.index("pottedplant")
    other = [i for i in range(len(names)) if i != c]
    layer = model.heads.classification.classifier
    states, edits = load_edits(args.patches, layer, c)
    original_hash = protected_hash(model, c)
    parameter_hashes = {}
    metrics = {m: {"images": 0, "max_target_probability_abs_error": 0.,
                   "target_label_mismatches": 0, "other_19_logits_mismatch_images": 0,
                   "detection_output_mismatch_images": 0, "mask_mismatch_images": 0} for m in states}
    with torch.inference_mode():
        for method in states:
            install_row(layer, c, states[method])
            parameter_hashes[method] = protected_hash(model, c)
            if parameter_hashes[method] != original_hash:
                raise ValueError(f"{method} changed parameters or buffers outside the allowed row/bias")
        for images, _, geometry, meta in loader_for(args.data, ids, cfg):
            image_ids = [r["image_id"] for r in meta]
            # Only the classifier is edited. Reuse identical unmodified backbone
            # features, re-run all three original heads and their post-processing.
            features = model.backbone(images.cuda(non_blocking=True))
            for method, state in states.items():
                install_row(layer, c, state)
                out = model.heads(features, geometry)
                logits = out["classification"]
                result = model.heads.predict(out, geometry, class_threshold=cfg["class_threshold"],
                                             score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
                if method == "A":
                    baseline_result = result
                    baseline_other = logits[:, other].clone()
                stat = metrics[method]
                stat["images"] += len(meta)
                stat["other_19_logits_mismatch_images"] += int(
                    (logits[:, other] != baseline_other).any(dim=1).sum().item())
                for iid, now, base in zip(image_ids, result, baseline_result):
                    actual = now["class_probabilities"][c].item()
                    want = float(expected[iid][method + "_prob"])
                    if not np.isfinite(actual) or not np.isfinite(want):
                        raise ValueError(f"{iid}: non-finite classifier output in {method}")
                    if method == "A" and float(expected[iid]["B_prob"]) != want:
                        raise ValueError(f"{iid}: threshold-only method B changed the class probability")
                    stat["max_target_probability_abs_error"] = max(
                        stat["max_target_probability_abs_error"], abs(actual - want))
                    stat["target_label_mismatches"] += int((actual >= .5) != (want >= .5))
                    stat["detection_output_mismatch_images"] += int(any(
                        not torch.equal(now[key], base[key]) for key in ("boxes", "scores", "labels")))
                    stat["mask_mismatch_images"] += int(not torch.equal(now["mask"], base["mask"]))
            if metrics["A"]["images"] % 40 == 0:
                print(f'verified {metrics["A"]["images"]}/{len(ids)} on A/C/D/E', flush=True)
        install_row(layer, c, states["A"])

    # B changes the decision threshold only. Its probabilities and raw weights
    # are exactly A; C/D/E were each installed and scored independently above.
    ok = all(s["images"] == len(ids) and s["max_target_probability_abs_error"] <= 1e-4
             and not any(s[k] for k in ("target_label_mismatches", "other_19_logits_mismatch_images",
                                        "detection_output_mismatch_images", "mask_mismatch_images"))
             for s in metrics.values())
    report = {"pass": ok, "epoch": 21, "images": len(ids), "checkpoint_sha256": EXPECTED_SHA256,
              "patches_sha256": sha256(args.patches), "class": names[c], "class_index": c,
              "allowed_parameters": list(PARAMS), "protected_state_sha256": parameter_hashes,
              "actual_installed_edits": edits, "per_method": metrics, "probability_abs_tolerance": 1e-4,
              "regression_protocol": "Original backbone executed once per batch in eval FP32; original three heads "
              "and post-processing executed anew for A/C/D/E on identical features. Compared all 19 logits, "
              "detection boxes/scores/labels and masks exactly. B probabilities checked against A from CSV."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if not ok:
        raise RuntimeError("Patch regression failed; see report")


if __name__ == "__main__":
    main()
