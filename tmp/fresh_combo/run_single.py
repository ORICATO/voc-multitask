"""Fresh forward evaluation of the sealed edited backbone with FCOS-assisted classification."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from plant_inference import plant_presence


ROOT = Path("/workspace/voc_epoch21_verify_20261204")
PREVIOUS = ROOT / "clean_plant3_20261205"
DATA = Path("/workspace/test_3/VOCdataset")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "_train"), str(ROOT / "_train/vendor"),
                str(ROOT / "baseline_deps"), str(PREVIOUS)]
from backbone import build_backbone
from data import VOCMultiTask, collate
from evaluation import _largest_plant_fraction
from metrics import confusion_matrix, detection_map, macro_f1
from model import MultiTaskModel
from voc_heads import MultiTaskHeads, VOC_CLASSES


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2 ** 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def evaluate():
    started = datetime.now(timezone.utc).isoformat()
    timer = time.monotonic()
    ckpt = PREVIOUS / "results/llm_edited.pt"
    split = PREVIOUS / "results/split.json"
    weights_hash = sha256(ckpt)
    split_hash = sha256(split)
    if weights_hash != "b4b1f9e8acfd549ba2768640fd4b4b26a45657fbb4bf29bc985a7e1dede65537":
        raise ValueError("Edited checkpoint SHA-256 mismatch")
    if split_hash != "59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a":
        raise ValueError("Frozen split SHA-256 mismatch")
    ids = json.loads(split.read_text(encoding="utf-8"))["hold"]
    assert len(set(ids)) == len(ids) == 158 and VOC_CLASSES[15] == "pottedplant"
    out = HERE / "output"
    out.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = saved["args"]
    assert saved["candidate"] == "region_context_moderate" and saved["source_epoch"] == 21
    assert cfg["class_threshold"] == 0.5
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(saved["model"], strict=True)
    model = model.float().cuda().eval().requires_grad_(False)
    del saved
    dataset = VOCMultiTask(DATA, ids, train=False, canvas=cfg["canvas"], with_original=True)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
    rows, predictions, truths, batch_sizes = [], [], [], []
    matrix = np.zeros((21, 21), dtype=np.int64)
    def record_forward(module, args, outputs):
        batch_sizes.append(int(args[0].shape[0]))
    hook = model.register_forward_hook(record_forward)
    print("START", started, torch.cuda.get_device_name(), weights_hash, flush=True)
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for images, _, geometry, samples in loader:
            outputs = model(images.cuda().float(), geometry)
            items = model.heads.predict(outputs, geometry, class_threshold=0.5,
                                       score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
            decisions = plant_presence(outputs["classification"], items).cpu().tolist()
            assert len(decisions) == len(samples) == len(items)
            for sample, item, decision in zip(samples, items, decisions):
                pred = {k: item[k].cpu().numpy() for k in ("boxes", "labels", "scores")}
                truth = {k: sample["original_" + k].numpy() for k in ("boxes", "labels")}
                predictions.append(pred)
                truths.append(truth)
                matrix += confusion_matrix([item["mask"].cpu().numpy()], [sample["original_mask"].numpy()])
                probs = item["class_probabilities"].float().cpu().tolist()
                labels = sample["class_labels"].tolist()
                fraction = _largest_plant_fraction(truth, sample["original_size"])
                scores = pred["scores"][pred["labels"] == 16]
                rows.append(dict(id=sample["image_id"], labels=labels, probs=probs, decisions=decision,
                                 label=labels[15], prob=probs[15], det=float(scores.max()) if scores.size else 0.,
                                 decision=decision[15], max_gt_area_fraction=fraction,
                                 small=labels[15] == 1 and fraction is not None and fraction < .05))
            print("FRESH_FORWARD", len(batch_sizes), len(rows), flush=True)
    hook.remove()
    torch.cuda.synchronize()
    assert [r["id"] for r in rows] == ids and batch_sizes == [8] * 19 + [6]
    labels = np.asarray([r["labels"] for r in rows])
    decisions = np.asarray([r["decisions"] for r in rows], dtype=bool)
    f1 = macro_f1(decisions, labels)
    map50, _ = detection_map(predictions, truths)
    union = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
    miou = float((matrix.diagonal()[union > 0] / union[union > 0]).mean())
    y = labels[:, 15]
    hit = decisions[:, 15]
    tp, fp, fn, tn = [int(x.sum()) for x in ((y == 1) & hit, (y == -1) & hit,
                                               (y == 1) & ~hit, (y == -1) & ~hit)]
    small = np.asarray([r["small"] for r in rows], dtype=bool)
    plant = dict(tp=tp, fp=fp, fn=fn, tn=tn, ignored=int((y==0).sum()),
                 precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn),
                 small_n=int(small.sum()), small_tp=int((small & hit).sum()),
                 small_fn_ids=[r["id"] for r in rows if r["small"] and not r["decision"]])
    tasks = dict(f1=f1, mAP50=float(map50), mIoU=miou, mean=(f1+float(map50)+miou)/3)
    write_json(out/"rows.json", rows)
    summary = dict(group="llm_edited_backbone_plus_fcos", candidate="region_context_moderate",
                   started_utc=started, ended_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=round(time.monotonic()-timer,3), gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), precision="FP32", checkpoint=str(ckpt),
                   checkpoint_sha256=weights_hash, split_sha256=split_hash, data_root=str(DATA),
                   n=len(rows), batch=8, forward_calls=len(batch_sizes), forward_batch_sizes=batch_sizes,
                   class_threshold=0.5, fusion_detection_threshold=0.5,
                   score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"],
                   runner_sha256=sha256(Path(__file__)), fusion_sha256=sha256(HERE/"plant_inference.py"),
                   rows_sha256=sha256(out/"rows.json"), plant=plant, tasks=tasks)
    write_json(out/"summary.json", summary)
    print("FRESH_COMBO_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    evaluate()
