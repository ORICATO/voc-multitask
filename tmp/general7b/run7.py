"""Fit physical segmentation-head edits on training images and select once on course development."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch


HERE = Path(__file__).resolve().parent
BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
LOCK_SHA = "0920b60b5e3b9fc4872cbd144da85f0b2aee3d52e26031269c4c2d3f069292f8"
RULES_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
SCORER_SHA = "c9a1f9c1d6039935ffd8fbef3b6bd41de93ad9b8aa1cb6c93c717c992e23a6a3"
EXPECTED = {"dev": (.9216643, .8109187, .8223708),
            "hold": (.9285994, .8123305, .8369601),
            "all": (.9262929, .8001006, .8303899)}
METRICS = ("macro_f1", "mAP50", "mIoU", "mean")


def sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
        return digest.hexdigest()


def edited_state(state, delta):
    edited = dict(state)
    for key, update in delta.items():
        old = state[key]
        assert old.dtype == update.dtype == torch.float32 and old.shape == update.shape, key
        assert torch.isfinite(update).all(), key
        edited[key] = old + update
    return edited


def materialize(base, recipe, dest):
    """Rebuild a normal, self-contained course checkpoint with its original config."""
    digest = sha(base)
    patch = torch.load(recipe, map_location="cpu", weights_only=True)
    assert digest == BASE_SHA == patch["base_sha256"]
    ckpt = torch.load(base, map_location="cpu", weights_only=True)
    ckpt["model"] = edited_state(ckpt["model"], patch["delta"])
    ckpt["general7b_edit"] = {"base_sha256": digest, "candidate": patch["candidate"],
                             "patch_sha256": sha(recipe)}
    with Path(dest).open("xb") as f:
        torch.save(ckpt, f)
    print("MATERIALIZED", dest, flush=True)


def read(path):
    return json.loads(Path(path).read_bytes())


@torch.inference_mode()
def main():
    root = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
    study = Path(os.environ.get("GENERAL7_PRIOR", root / "clean_plant3_20261205/overall5_20261205_082808_4i1vcyo_"))
    sys.path.insert(0, str(study))
    import overall5 as ev
    import editor7
    assert sha(ev.__file__) == SCORER_SHA and sha(ev.rules.__file__) == RULES_SHA
    weights = Path(os.environ.get("GENERAL7_ORIGINAL", root / "best_epoch21_model.pth"))
    split_file = Path(os.environ.get("GENERAL7_SPLIT", ev.SPLIT_FILE))
    assert sha(weights) == BASE_SHA and sha(split_file) == ev.SPLIT_SHA
    lock = study / "output" / "selection.json"
    assert sha(lock) == LOCK_SHA
    joint = read(lock)["selected"]
    native = {"cls": "native", "seg": "identity", "det": "identity"}
    grids = {task: ["identity", key] for task, key in joint.items()}
    splits = {key: read(split_file)[key] for key in ("dev","hold")}
    current = torch.load(weights, map_location="cpu", weights_only=True)
    assert current["epoch"] == 20
    cfg, state = current["args"], current["model"]
    del current
    train, ordered = ev.split_ids(ev.DATA, cfg["seed"], cfg["train_ratio"])
    assert len(set(train)) == len(train) and set(train).isdisjoint(ordered)
    assert len(set(ordered)) == len(ordered) == 315 and len(splits["dev"]) == 157 and len(splits["hold"]) == 158
    assert set(splits["dev"] + splits["hold"]) == set(ordered)
    assert list(ordered) == read(study / "output" / "summary.json")["official_order"]
    candidates = list(editor7.GRID)
    assert candidates[0] == "identity" and len(set(candidates)) == len(candidates)
    ev.OUT = Path(os.environ.get("GENERAL7_OUTPUT", HERE / "output"))
    ev.OUT.mkdir(exist_ok=False)
    protocol = dict(started_utc=ev.now(), train_ids=list(train), dev_ids=splits["dev"], hold_ids=splits["hold"],
                    official_order=list(ordered), classes=list(ev.VOC_CLASSES), candidates=candidates,
                    selection="Highest 3-task unweighted mean under frozen joint rules on dev. Within 1e-12 use first listed.",
                    base_sha256=BASE_SHA, joint_sha256=LOCK_SHA, split_sha256=ev.SPLIT_SHA,
                    locked_rules=joint, scoring=list(METRICS), gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), batch=8, precision="FP32",
                    source_sha256={p.name:sha(p) for p in (Path(__file__),Path(editor7.__file__),Path(ev.__file__),Path(ev.rules.__file__))})
    ev.save("protocol.json", protocol)
    protocol_sha = sha(ev.OUT / "protocol.json")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ev.MultiTaskModel(ev.build_backbone(None,pretrained=False), ev.MultiTaskHeads())
    model.load_state_dict(state, strict=True)
    model.float().cuda().eval().requires_grad_(False)
    train_set = ev.VOCMultiTask(ev.DATA, train, train=False, canvas=cfg["canvas"], with_original=True)
    loader = ev.DataLoader(train_set, batch_size=8,num_workers=0,shuffle=False,collate_fn=ev.collate)
    counter = []

    def checked_loader():
        for batch in loader:
            ids = [sample["image_id"] for sample in batch[3]]
            counter.extend(ids)
            if len(counter) % 80 == 0:
                print("FIT", len(counter), len(train), flush=True)
            yield batch

    print("FIT_START",len(train),flush=True)
    basis, diagnostics = editor7.fit(model, checked_loader(), torch.device("cuda"))
    assert counter == list(train)
    ev.save("fit_diagnostics.json", diagnostics)
    print("FIT_DONE",len(counter),flush=True)
    patches = {}
    for name in candidates:
        patch = editor7.make_delta(model,basis,name)
        patches[name] = {k:v.detach().cpu().contiguous().clone() for k,v in patch.items()}
        assert all(k in dict(model.named_parameters()) for k in patch)
    assert not patches["identity"] or all(torch.count_nonzero(x)==0 for x in patches["identity"].values())
    del basis
    selection_scores = {}
    sizes = {}
    for name in candidates:
        model.load_state_dict(edited_state(state,patches[name]), strict=True)
        tag = "candidate_" + name
        rows, sizes[tag] = ev.collect(model,cfg,splits["dev"],{task:[key] for task,key in joint.items()},tag)
        selection_scores[name] = ev.scores(rows,joint)
        print("CANDIDATE",name,{m:selection_scores[name][m] for m in METRICS},flush=True)
        (ev.OUT / (tag+".jsonl")).unlink()
    highest = max(rec["mean"] for rec in selection_scores.values())
    chosen = next(name for name in candidates if selection_scores[name]["mean"] >= highest-1e-12)
    profile = {n:{k:dict(shape=list(t.shape),l2=float(t.norm()), max_abs=float(t.abs().max()), changed=int(torch.count_nonzero(t)))
                  for k,t in patch.items()} for n,patch in patches.items()}
    patch_path = ev.OUT / "selected_delta.pt"
    torch.save({"base_sha256":BASE_SHA,"candidate":chosen,"delta":patches[chosen]},patch_path)
    del patches
    ev.save("selection.json", dict(sealed_utc=ev.now(), selected=chosen, development=selection_scores, edits=profile,
                                   protocol_sha256=protocol_sha, patch_sha256=sha(patch_path)))
    lock_sha = sha(ev.OUT / "selection.json")
    print("GENERAL7_LOCKED",chosen, lock_sha,flush=True)
    scores = {}
    for version in ("baseline","selected"):
        if version == "baseline":
            model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["model"], strict=True)
        else:
            patch = torch.load(patch_path,map_location="cpu",weights_only=True)
            assert patch["base_sha256"] == sha(weights) and patch["candidate"]==chosen
            model.load_state_dict(edited_state(state,patch["delta"]),strict=True)
        bysplit = {}
        for sp,ids in splits.items():
            assert sha(ev.OUT / "selection.json") == lock_sha
            tag = version+"_"+sp
            rr, sizes[tag] = ev.collect(model,cfg,ids,grids,tag)
            for row in rr:
                row["cls"]["native"] = [p >= cfg["class_threshold"] for p in row["class_probabilities"]]
            ev.save_rows(tag,rr)
            bysplit[sp] = rr
        byid = {r["id"]:r for rr in bysplit.values() for r in rr}
        bysplit["all"] = [byid[i] for i in ordered]
        scores[version] = {sp:{mode:ev.scores(rr,recipe) for mode,recipe in (("native",native),("joint",joint))}
                           for sp,rr in bysplit.items()}
        expected = selection_scores["identity" if version=="baseline" else chosen]
        assert scores[version]["dev"]["joint"] == expected

    drift = {sp:{m:scores["baseline"][sp]["joint"][m]-value for m,value in zip(METRICS,values)}
             for sp,values in EXPECTED.items()}
    check = max(abs(x) for v in drift.values() for x in v.values())
    evidence = {p.name:sha(p) for p in sorted(ev.OUT.iterdir()) if p.is_file()}
    ev.save("summary.json",dict(finished_utc=ev.now(),selected=chosen,scores=scores,baseline_vs_ablation6=drift,
                                baseline_within_0_001=check<.001, batches=sizes,
                                counts={**{s:len(ids) for s,ids in splits.items()},"train":len(train),"all":len(ordered)},
                                selection_sha256=lock_sha,artifacts=evidence))
    print("GENERAL7_DONE",chosen, scores["baseline"]["all"]["joint"]["mean"],scores["selected"]["all"]["joint"]["mean"],flush=True)


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="--materialize":
        materialize(*sys.argv[2:])
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit("Use python run7.py or python run7.py --materialize base_checkpoint selected_delta.pt output_checkpoint")
