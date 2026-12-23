"""Final predictions for frozen validation-selected configurations. No target data is accepted."""
import argparse
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path

import torch

from cache_raw import setup
from deliver import export_predictions, save_package
from evaluation import OUT, save_json
from inference import extract_batch, model_required, postprocess, preprocess
from predict_one import load_weights
from quality import load_models


LOCK = "9974cb297083df6fd0dca32c28a9ee1b172fcef913a3277bc3e22ae4528843ed"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked_plans():
    path = OUT / "selected.json"
    if digest(path) != LOCK:
        raise ValueError("The validation shortlist has changed")
    record = json.loads(path.read_text(encoding="utf-8"))
    for k, expected in record["auxiliary_sha256"].items():
        if digest(OUT / f"box_{k}.txt") != expected:
            raise ValueError("The frozen detector quality parameters have changed")
    return record["plans"]


def main():
    plans = locked_plans()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", choices=list(plans), help="Defaults to all four locked configurations.")
    args = parser.parse_args()
    ids = args.ids.read_text(encoding="utf-8-sig").split()
    if len(ids) != 700 or len(set(ids)) != 700 or any(not re.fullmatch(r"[0-9]{4}_[0-9]{6}", i) for i in ids):
        parser.error("Expected the unique 700 ID list")
    if not all((args.images / f"{i}.jpg").is_file() for i in ids):
        parser.error("Image directory does not cover the expected 700 IDs")
    if args.recipe:
        plans = {args.recipe: plans[args.recipe]}
    setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_weights(args.checkpoint, device)
    quality = load_models() if model_required(plans) else {}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, cfg in plans.items():
        dest = args.output / name
        log = dest / "export.json"
        if log.exists():
            earlier = json.loads(log.read_text(encoding="utf-8"))
            if (earlier["selection_sha256"] != LOCK or earlier["ids_sha256"] != digest(args.ids)
                    or earlier["package_sha256"] != digest(dest/"predictions.zip")):
                raise ValueError("An existing output has a different manifest")
            print("Already exported", name, flush=True)
            continue
        start = time.monotonic()
        predictions, seen = [], []
        hook = model.backbone.register_forward_hook(lambda m, x, y: seen.append(len(x[0])))
        try:
            for offset in range(0, len(ids), 4):
                samples = [preprocess(args.images/f"{sid}.jpg", cfg["size"]) for sid in ids[offset:offset+4]]
                raw = extract_batch(model, samples)
                batch = postprocess(raw, {name:cfg}, quality, device)
                predictions.extend(batch[name]["joint"])
                if len(predictions) % 256 == 0:
                    print(name, len(predictions), "/ 700", flush=True)
        finally:
            hook.remove()
        if seen != [4]*175 or len(predictions) != len(ids):
            raise RuntimeError("Unexpected forward-pass count")
        if digest(OUT / "selected.json") != LOCK:
            raise RuntimeError("Validation selection changed during inference")
        folder = dest / "predictions"
        skipped = export_predictions(folder, predictions, ids)
        save_package(folder)
        with zipfile.ZipFile(dest/"predictions.zip") as z:
            if len(z.namelist()) != 1420 or z.testzip() is not None:
                raise ValueError("Incomplete final package")
        save_json(log, {"recipe":name, "selection_sha256":LOCK, "ids_sha256":digest(args.ids),
                        "images":len(ids), "backbone_batches":len(seen), "images_seen_by_backbone":sum(seen),
                        "package_sha256":digest(dest/"predictions.zip"), "omitted_degenerate_boxes":skipped})
        print(f"{name} 700/700 exported, {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
