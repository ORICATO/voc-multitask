"""Paired ablation of fixed checkpoint weights and frozen inference rules."""
import json
import os
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
DEFAULT_STUDY = ROOT / "clean_plant3_20261205/overall5_20261205_082808_4i1vcyo_"
STUDY = Path(os.environ.get("ABLATION6_PRIOR_DIR", DEFAULT_STUDY))
sys.path.insert(0, str(STUDY))
import overall5 as evaluation


NATIVE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
LOCK_SHA = "0920b60b5e3b9fc4872cbd144da85f0b2aee3d52e26031269c4c2d3f069292f8"
OLD_SUMMARY_SHA = "55981f23e14600b64d7677d15aab901c9a2ad962523bc938a7c716fdcab38e33"
SOURCE_SHA = {
    "overall5.py": "c9a1f9c1d6039935ffd8fbef3b6bd41de93ad9b8aa1cb6c93c717c992e23a6a3",
    "overall_rules.py": "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b",
}
CHECKPOINT = {
    "original": Path(os.environ.get("ABLATION6_ORIGINAL", ROOT / "best_epoch21_model.pth")),
    "edited": Path(os.environ.get("ABLATION6_EDITED", evaluation.WEIGHTS)),
}
SPLIT_FILE = Path(os.environ.get("ABLATION6_SPLIT", evaluation.SPLIT_FILE))
evaluation.OUT = HERE / "output"
METRICS = ("macro_f1", "mAP50", "mIoU", "mean")
HISTORICAL_NATIVE = dict(zip(METRICS, (
    0.8761408097351765, 0.7884003953077368, 0.8219496613678406, 0.8288302888035846)))


def load_json(path):
    return json.loads(path.read_bytes())


def verify_hash(path, expected):
    digest = evaluation.sha(path)
    if digest != expected:
        raise ValueError(f"{path} hash mismatch: {digest}")
    return digest


def collect_checkpoint(tag, model, cfg, splits, order, recipes):
    joint = recipes["joint"]
    grid = {task: ["identity", key] for task, key in joint.items()}
    batches = {}
    rows_by_split = {}
    for split, ids in splits.items():
        file_tag = f"{tag}_{split}"
        rows, batches[file_tag] = evaluation.collect(model, cfg, ids, grid, file_tag)
        for row in rows:
            row["cls"]["native"] = [p >= cfg["class_threshold"] for p in row["class_probabilities"]]
            assert row["cls"]["native"][:15] == row["cls"]["identity"][:15]
            assert row["cls"]["native"][16:] == row["cls"]["identity"][16:]
        evaluation.save_rows(file_tag, rows)
        rows_by_split[split] = rows
    by_id = {r["id"]: r for rows in rows_by_split.values() for r in rows}
    rows_by_split["all"] = [by_id[i] for i in order]
    metrics = {split: {name: evaluation.scores(rows, recipe) for name, recipe in recipes.items()}
               for split, rows in rows_by_split.items()}
    for group in metrics.values():
        assert group["joint"]["plant"] == group["plant_assist"]["plant"]
        for key in ("mAP50", "mIoU"):
            assert group["native"][key] == group["plant_assist"][key]
    return metrics, batches


def minus(left, right):
    return {m: left[m] - right[m] for m in METRICS}


def main():
    evaluation.OUT.mkdir(exist_ok=False)
    for name, digest in SOURCE_SHA.items():
        verify_hash(STUDY / name, digest)
    assert Path(evaluation.__file__).resolve() == (STUDY / "overall5.py").resolve()
    assert Path(evaluation.rules.__file__).resolve() == (STUDY / "overall_rules.py").resolve()
    old_out = STUDY / "output"
    verify_hash(old_out / "selection.json", LOCK_SHA)
    verify_hash(old_out / "summary.json", OLD_SUMMARY_SHA)
    verify_hash(SPLIT_FILE, evaluation.SPLIT_SHA)
    old = load_json(old_out / "summary.json")
    locked = load_json(old_out / "selection.json")["selected"]
    assert locked == old["selected"] == {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}
    recipes = {"native": {**evaluation.IDENTITY, "cls": "native"},
               "plant_assist": evaluation.IDENTITY, "joint": locked}
    saved_split = load_json(SPLIT_FILE)
    splits = {k: saved_split[k] for k in ("dev", "hold")}
    order = old["official_order"]
    assert len(splits["dev"]) == 157 and len(splits["hold"]) == 158
    assert len(order) == len(set(order)) == len(set(splits["dev"] + splits["hold"])) == 315
    assert set(order) == set(splits["dev"] + splits["hold"])
    hashes = {"original": NATIVE_SHA, "edited": evaluation.WEIGHTS_SHA}
    checkpoints = {name: {"path": str(path), "sha256": verify_hash(path, hashes[name])}
                   for name, path in CHECKPOINT.items()}
    assert evaluation.VOC_CLASSES[15] == "pottedplant"
    protocol = dict(started_utc=evaluation.now(), recipes=recipes, checkpoints=checkpoints,
                    selection_sha256=LOCK_SHA, split_sha256=evaluation.SPLIT_SHA,
                    historical_summary_sha256=OLD_SUMMARY_SHA,
                    sources={**SOURCE_SHA, "ablation6.py": evaluation.sha(Path(__file__))},
                    dev_ids=splits["dev"], hold_ids=splits["hold"], classes=list(evaluation.VOC_CLASSES),
                    batch=8, precision="FP32", gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    design="Two checkpoints, three fixed inference modes, identical images and geometry; no tuning.")
    evaluation.save("protocol.json", protocol)
    protocol_sha = evaluation.sha(evaluation.OUT / "protocol.json")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    scores, batch_sizes = {}, {}
    reference_settings = None
    for tag, path in CHECKPOINT.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if tag == "original":
            assert payload["epoch"] == 20
        else:
            assert payload["source_epoch"] == 21 and payload["candidate"] == "c5_local_roi_gain12__budget"
        cfg = payload["args"]
        settings = {k: cfg[k] for k in ("canvas", "seed", "train_ratio", "class_threshold", "score_threshold", "nms_iou")}
        assert cfg["class_threshold"] == .5
        assert reference_settings is None or settings == reference_settings
        reference_settings = settings
        assert list(evaluation.split_ids(evaluation.DATA, cfg["seed"], cfg["train_ratio"])[1]) == order
        model = evaluation.MultiTaskModel(evaluation.build_backbone(None, pretrained=False), evaluation.MultiTaskHeads())
        model.load_state_dict(payload["model"], strict=True)
        del payload
        model.float().cuda().eval().requires_grad_(False)
        scores[tag], batches = collect_checkpoint(tag, model, cfg, splits, order, recipes)
        batch_sizes.update(batches)
        print("CHECKPOINT", tag, {m: scores[tag]["all"][m]["mean"] for m in recipes}, flush=True)
        del model
    effects = {}
    for split in (*splits, "all"):
        base, edit = (scores[w][split] for w in ("original", "edited"))
        weight_effects = {mode: minus(edit[mode], base[mode]) for mode in recipes}
        effects[split] = dict(weight_effect_by_mode=weight_effects,
                              joint_minus_native_by_weight={w: minus(scores[w][split]["joint"], scores[w][split]["native"])
                                                            for w in CHECKPOINT},
                              interaction_joint_vs_native=minus(weight_effects["joint"], weight_effects["native"]),
                              interaction_joint_vs_plant_assist=minus(weight_effects["joint"], weight_effects["plant_assist"]))
    reproduction = {"original_native_all_minus_historical": minus(scores["original"]["all"]["native"], HISTORICAL_NATIVE),
                    "edited_minus_prior": {sp: {mode: minus(scores["edited"][sp][mode], old["scores"][sp][old_mode])
                                      for mode, old_mode in (("plant_assist", "incumbent"), ("joint", "selected"))}
                                           for sp in (*splits, "all")}}
    outputs = {p.name: evaluation.sha(p) for p in sorted(evaluation.OUT.iterdir()) if p.is_file()}
    assert outputs["protocol.json"] == protocol_sha
    assert sum(map(len, batch_sizes.values())) == 80
    evaluation.save("summary.json", dict(finished_utc=evaluation.now(), scores=scores, effects=effects,
                    reproduction=reproduction, forward_batch_sizes=batch_sizes, official_order=order,
                    settings=reference_settings, artifacts=outputs, protocol_sha256=protocol_sha))
    print("ABLATION6_DONE", scores["original"]["all"]["joint"]["mean"], scores["edited"]["all"]["joint"]["mean"], flush=True)


if __name__ == "__main__":
    main()
