"""Replay the existing six VOC_1214 EMA-30 checkpoints. No training or calibration."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import os
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BUNDLE = PROJECT / "最新模型_VOC_1214"
REF = BUNDLE / "模型与对照/VOC_1214"
RUNS = PROJECT / "tmp/voc1214"
CACHE = PROJECT / "tmp/voc1214_kd_verification"
os.environ["VOC_DATA"] = str(BUNDLE / "复现数据/VOCdataset")
os.environ["VOC_WORK"] = str(RUNS)
sys.path[:0] = [str(REF / "src"), str(REF / "local/lib")]

import numpy as np
import torch
from infer import inputs, new_net, native, finish
from metrics import confusion, report
from protocol import split, targets, load, read, idsha, sha, save

KEYS = ["F1", "AP50", "AP75", "mIoU", "mean"]


@torch.inference_mode()
def evaluate(run, fit, ids, samples, row):
    t = time.monotonic()
    weights = RUNS / run / "ema_30.pt"
    archive = REF / "experiments/training" / run
    config = read(archive / "config.json")
    assert config["train_hash"] == idsha(fit) and config["held_hash"] == idsha(ids)
    assert not set(fit).intersection(ids)
    assert config["args"].get("kd", 0) == int(run.startswith("D"))
    assert sha(weights) == row["sha256"]
    assert read(archive / "complete.json")["optimizer_steps"] == 3160
    net = new_net(weights, "cuda", config["args"]["width"])
    calls = []
    hook = net.backbone.register_forward_hook(lambda m, x, z: calls.append(len(x[0])))
    pred = []
    det = []
    mats = []
    gt = []
    y = targets(ids)
    for image, mask, boxes, categories in samples:
        x, v, g = inputs([image], 576, "cuda")
        r = finish(native(net(x, v), 0, g[0]), "native")
        pred.append(r["present"])
        det.append(r["det"])
        mats.append(confusion(r["mask"], mask))
        gt.append((boxes, categories))
    hook.remove()
    assert calls == [1] * len(ids)
    pred, mats = np.stack(pred), np.stack(mats)
    result = report(y, pred, gt, det, mats)
    deviations = {k: float(result[k]) - float(row[k]) for k in KEYS}
    print(run, len(ids), "FP32", [round(result[k]*100, 6) for k in KEYS],
          "max abs deviation", max(map(abs, deviations.values())),
          round(time.monotonic() - t, 2), "s", flush=True)
    file = CACHE / (run + ".npz")
    np.savez_compressed(file, ids=ids, y=y, pred=pred, mats=mats,
                        det=np.concatenate(det), lengths=[len(x) for x in det],
                        boxes=np.concatenate([g[0] for g in gt]),
                        classes=np.concatenate([g[1] for g in gt]),
                        counts=[len(g[1]) for g in gt])
    return dict(checkpoint=row["sha256"], fit=idsha(fit), held=idsha(ids),
                backbone_calls=len(calls), scores=result,
                diff_from_archive=deviations, arrays_sha256=sha(file))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with (REF / "experiments/checkpoint_scores.csv").open(encoding="utf-8-sig") as f:
        scores = {r["run"]: r for r in csv.DictReader(f)
                  if r["checkpoint"] == "fp32_e30_576" and r["mode"] == "native"}
    results = {}
    seen = set()
    for i in range(3):
        fit, ids = split(i)
        assert not seen.intersection(ids)
        seen.update(ids)
        with ThreadPoolExecutor(max_workers=4) as pool:
            samples = list(pool.map(load, ids))
        for letter in "AD":
            run = f"{letter}{i}"
            results[run] = evaluate(run, fit, ids, samples, scores[run])
        del samples
    assert len(seen) == 944
    save(HERE / "replay.json", results)
    print("All 944 development images re-scored for both groups.", flush=True)


if __name__ == "__main__":
    main()
