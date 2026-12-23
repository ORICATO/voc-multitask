"""Run the preregistered shared-stem comparison, with a sealed selection before final evaluation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import bench
import control
import llm_editor


METRICS = ("f1", "mAP50", "mIoU")
KEYS = ("backbone.stem.0.weight", "backbone.stem.0.bias")
PROGRAMS = {"control": control, "llm": llm_editor}


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def signature(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def atomic_save(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, value):
    def write(temp):
        temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    atomic_save(path, write)


def save_tensors(path, value):
    # A file object gives the archive a stable internal name across atomic saves.
    def write(temp):
        with temp.open("wb") as handle:
            torch.save(value, handle)
    atomic_save(path, write)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_tensors(tensors):
    digest = hashlib.sha256()
    for key in sorted(tensors):
        tensor = tensors[key].detach().cpu().contiguous()
        digest.update(json_bytes([key, str(tensor.dtype), list(tensor.shape)]))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def protected_digest(model):
    return digest_tensors({k: t for k, t in model.state_dict().items() if k not in KEYS})


def digest_data(data, ids, *, labeled):
    folder = Path(data) / "trainval"
    files = [folder / "trainval_images" / (i + ".jpg") for i in ids]
    if labeled:
        files.extend((folder / "trainval_classification").glob("*_trainval.txt"))
        for i in ids:
            files.extend([folder / "trainval_annotations" / (i + ".xml"),
                          folder / "trainval_segmentations" / (i + ".png")])
    return signature([[p.relative_to(folder).as_posix(), digest_file(p)] for p in sorted(files)])


def split_train(train, val):
    if (len(train), len(val), len(set(train + val))) != (1258, 315, 1573):
        raise ValueError("Expected 1258 unique training and 315 disjoint validation IDs")
    ordered = sorted(train, key=lambda x: (hashlib.sha256(("shared-v1/" + x).encode()).digest(), x))
    return ordered[:48], ordered[48:240]


def summarize_candidate(clean, target, base_clean, base_target, order):
    dc = {k: clean[k] - base_clean[k] for k in METRICS}
    dt = {k: target[k] - base_target[k] for k in METRICS}
    eligible = min(dc.values()) >= -0.01 and min(dt.values()) > 0
    score = [eligible, min(dt.values()), min(dc.values()), sum(target[k] for k in METRICS) / 3, -order]
    return {"eligible": eligible, "delta_clean": dc, "delta_target": dt, "rank": score}


def choose_target(scores):
    drops = {c: {k: scores["clean"][k] - scores[c][k] for k in METRICS}
             for c in ("contrast", "noise")}
    qualified = [c for c in drops if min(drops[c].values()) >= 0.01]
    target = max(qualified, key=lambda c: min(drops[c].values()), default=None)
    return target, drops


def checked_patch(model, patch):
    if set(patch) != set(KEYS):
        raise ValueError(f"Only absolute replacements of {KEYS} are allowed")
    original = dict(model.named_parameters())
    if sum(original[k].numel() for k in KEYS) != 6272:
        raise ValueError("Unexpected shared-stem size")
    out = {}
    for k in KEYS:
        v = patch[k].detach().cpu().contiguous()
        if v.shape != original[k].shape or v.dtype != original[k].dtype or not torch.isfinite(v).all():
            raise ValueError(f"Invalid stem tensor {k}")
        out[k] = v.clone()
    return out


@torch.no_grad()
def apply_patch(model, patch):
    params = dict(model.named_parameters())
    for k in KEYS:
        params[k].copy_(patch[k])


def fixed_json(path, obj):
    if path.exists():
        if read_json(path) != obj:
            raise RuntimeError(f"Input or sealed decision changed in {path}. Use a separate output directory.")
    else:
        save_json(path, obj)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "weights", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stage", choices=("all", "baseline", "select", "final"), default="all")
    return p.parse_args()


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print("Loading original model and fingerprinting development inputs", flush=True)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, cfg, train, val = bench.setup(args.code, args.weights, args.data, device)
    model.eval().requires_grad_(False)
    calib, dev = split_train(train, val)
    src = Path(__file__).resolve().parent
    scripts = {name: digest_file(src / name) for name in ("run.py", "bench.py", "llm_editor.py", "control.py")}
    baseline_code = {p.relative_to(args.code).as_posix(): digest_file(p) for p in args.code.rglob("*.py")}
    import timm
    from PIL import __version__ as pillow_version
    env = {"torch": str(torch.__version__), "numpy": str(np.__version__), "pillow": pillow_version,
           "timm": str(timm.__version__), "device": str(device), "precision": "fp32",
           "cuda": torch.version.cuda, "hip": torch.version.hip, "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    protocol = {"scripts": scripts, "baseline_code_sha256": signature(baseline_code),
                "weights_sha256": digest_file(args.weights), "batch": args.batch, "env": env,
                "split_sha256": digest_file(args.data / "split_trainval.txt"),
                "calibration_ids": calib, "dev_ids": dev, "val_ids": val,
                "calibration_rgb_sha256": digest_data(args.data, calib, labeled=False),
                "dev_data_sha256": digest_data(args.data, dev, labeled=True),
                "historical_disclosure": "Humans previously inspected this baseline on the 315-image validation split; it is a fixed holdout for this edit comparison, not a historically unseen test set."}
    fixed_json(out / "protocol.json", protocol)
    run_id = signature(protocol)
    original = checked_patch(model, {k: model.state_dict()[k] for k in KEYS})
    base_hash = digest_tensors(original)
    protected = protected_digest(model)

    def verify_protected():
        if protected_digest(model) != protected:
            raise RuntimeError("A parameter or buffer outside the allowed shared stem has changed")

    def evaluate(split, ids, data_sha, family, name, condition, patch_sha):
        key = signature([run_id, split, ids, data_sha, patch_sha, condition])
        path = out / "evaluations" / split / family / name / (condition + ".json")
        if path.exists():
            record = read_json(path)
            if record["key"] != key:
                raise RuntimeError(f"Evaluation cache fingerprint mismatch at {path}")
            print(f"Cached {split}/{family}/{name}/{condition}", flush=True)
            return record["metrics"]
        print(f"Evaluating {split}/{family}/{name}/{condition} on {len(ids)} images", flush=True)
        m = bench.evaluate(model, cfg, args.data, ids, condition, args.batch, device)
        if m["n"] != len(ids) or not all(math.isfinite(m[k]) for k in METRICS):
            raise ValueError("Incomplete or non-finite task evaluation")
        save_json(path, {"key": key, "patch_sha256": patch_sha, "condition": condition, "metrics": m})
        print(f"Completed {split}/{family}/{name}/{condition}", flush=True)
        return m

    def dev_eval(family, name, condition, sha):
        return evaluate("dev", dev, protocol["dev_data_sha256"], family, name, condition, sha)

    base_dev = {c: dev_eval("baseline", "original", c, base_hash) for c in bench.CONDITIONS}
    target, drops = choose_target(base_dev)
    baseline = {"run_id": run_id, "metrics": base_dev, "drops": drops, "target": target}
    fixed_json(out / "baseline.json", baseline)
    if args.stage == "baseline":
        return

    lock_path = out / "selection.json"
    if args.stage == "final" and not lock_path.exists():
        raise RuntimeError("Final stage requires a sealed selection.json. Run --stage select first.")
    if lock_path.exists():
        lock = read_json(lock_path)
        if lock["run_id"] != run_id or lock["target"] != target:
            raise RuntimeError("Sealed selection does not match the current run")
    else:
        champions = {}
        table = []
        if target is not None:
            def pairs_factory():
                return bench.iter_pairs(cfg, args.data, calib, target, args.batch, device)
            for family, program in PROGRAMS.items():
                apply_patch(model, original)
                patches = program.propose(model, target, pairs_factory)
                if len(patches) != 4 or digest_tensors({k: model.state_dict()[k] for k in KEYS}) != base_hash:
                    raise ValueError("Expected four proposals from the unmodified baseline stem")
                verify_protected()
                family_rows = []
                family_patches = {}
                for order, (name, tensors) in enumerate(patches.items()):
                    patch = checked_patch(model, tensors)
                    sha = digest_tensors(patch)
                    apply_patch(model, patch)
                    clean = dev_eval(family, name, "clean", sha)
                    damaged = dev_eval(family, name, target, sha)
                    row = {"family": family, "candidate": name, "patch_sha256": sha,
                           "metrics": {"clean": clean, target: damaged},
                           **summarize_candidate(clean, damaged, base_dev["clean"], base_dev[target], order)}
                    family_rows.append(row)
                    family_patches[name] = patch
                champion = max(family_rows, key=lambda r: r["rank"])
                table.extend(family_rows)
                patch_file = f"{family}_champion_patch.pt"
                save_tensors(out / patch_file, family_patches[champion["candidate"]])
                champions[family] = {**champion, "patch_file": patch_file, "file_sha256": digest_file(out / patch_file)}
        verify_protected()
        winner = max(champions, key=lambda f: champions[f]["rank"], default=None)
        lock = {"run_id": run_id, "target": target, "candidates": table, "champions": champions,
                "winner": winner, "eligible": bool(winner and champions[winner]["eligible"]),
                "unmodified_state_sha256": protected, "allowed_keys": list(KEYS), "edit_budget_elements": 6272}
        fixed_json(lock_path, lock)
    if args.stage == "select":
        return

    verify_protected()
    if protected != lock["unmodified_state_sha256"]:
        raise RuntimeError("Protected model state differs from sealed selection")
    val_digest = digest_data(args.data, val, labeled=True)
    final_inputs = {"validation_sha256": val_digest, "selection_sha256": digest_file(lock_path)}
    fixed_json(out / "final_inputs.json", final_inputs)
    apply_patch(model, original)
    final_metrics = {"baseline": {c: evaluate("final", val, val_digest, "baseline", "original", c, base_hash)
                                  for c in bench.CONDITIONS}}
    exported = None
    for family, item in lock["champions"].items():
        path = out / item["patch_file"]
        if digest_file(path) != item["file_sha256"]:
            raise RuntimeError(f"Sealed {family} patch file has changed")
        patch = checked_patch(model, torch.load(path, map_location="cpu", weights_only=True))
        if digest_tensors(patch) != item["patch_sha256"]:
            raise RuntimeError(f"Sealed {family} weights have changed")
        apply_patch(model, patch)
        sha = digest_tensors({k: model.state_dict()[k] for k in KEYS})
        if sha != item["patch_sha256"]:
            raise RuntimeError("The installed stem differs from the selected stem")
        final_metrics[family] = {c: evaluate("final", val, val_digest, family, item["candidate"], c, sha)
                                 for c in bench.CONDITIONS}
        verify_protected()
        if family == lock["winner"]:
            dest = out / "winner.pt"
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            checkpoint = {"model": state, "args": cfg, "source_weights_sha256": protocol["weights_sha256"],
                          "family": family, "candidate": item["candidate"], "patch_sha256": sha}
            save_tensors(dest, checkpoint)
            del checkpoint, state
            reloaded = torch.load(dest, map_location="cpu", weights_only=True)
            saved = reloaded["model"]
            if (set(saved) != set(model.state_dict()) or digest_tensors({k: saved[k] for k in KEYS}) != sha
                    or digest_tensors({k: v for k, v in saved.items() if k not in KEYS}) != protected):
                raise RuntimeError("Exported complete model failed state verification")
            model.load_state_dict(saved, strict=True)
            del saved, reloaded
            exported = {"file": dest.name, "sha256": digest_file(dest), "strict_reload_verified": True}
    verify_protected()
    final = {"run_id": run_id, "target": target, "winner": lock["winner"], "dev_eligible": lock["eligible"],
             "no_eligible_target": target is None, "validation_count": len(val), "metrics": final_metrics,
             "champions": lock["champions"], "checkpoint": exported, "protected_state_verified": True,
             "allowed_keys": list(KEYS), "edit_budget_elements": 6272, **final_inputs,
             "historical_disclosure": protocol["historical_disclosure"]}
    save_json(out / "final.json", final)
    print("Completed final.json", flush=True)


if __name__ == "__main__":
    main(cli())
