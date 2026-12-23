"""Paired validation of the unchanged epoch-21 model with the archived joint rules."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

TEMP = Path(__file__).resolve().parent
sys.path.extend([str(TEMP / "external11"), str(TEMP / "shared_backbone_wsp")])
import evaluate11 as ev
import bench
from data import VOCMultiTask, split_ids
from metrics import confusion_matrix, detection_map, macro_f1


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, unused_head, cfg, protocol = ev.load_models()
    del unused_head
    data = ev.PROJECT / "VOCdataset"
    _, ids = split_ids(data, cfg["seed"], cfg["train_ratio"])
    val_dir = next(ev.PROJECT.glob("*Cloud Studio*"))
    assert ids == (val_dir / "val_ids.txt").read_text().split()
    dataset = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"], with_original=True)
    recipe = protocol["recipe"]
    conditions = ["clean", "dark", "contrast", "blur", "noise"]
    result = {"n": len(ids), "precision": "FP32", "gpu": torch.cuda.get_device_name(),
              "checkpoint_sha256": ev.BASE_SHA, "rules": recipe, "conditions": {
                  "dark": "multiply original 8-bit RGB by 0.5, round to nearest",
                  "contrast": "0.5 + 0.25 * (RGB - 0.5) in [0,1], round to RGB8",
                  "blur": "PIL GaussianBlur(radius=2) at original resolution",
                  "noise": "independent Gaussian RGB noise, sigma 0.12 in [0,1], seeded by image ID"},
              "metrics_percent": {}}
    out = TEMP.parent / "outputs" / "第21轮原权重联合推理_成像条件对照.json"
    batch_size = 6
    acc = {k: {"cls": [], "pred": [], "cm": np.zeros((21, 21), dtype=np.int64)} for k in conditions}
    labels, truths = [], []
    for start in range(0, len(ids), batch_size):
        samples = [dataset[i] for i in range(start, min(len(ids), start + batch_size))]
        geos = [s["geometry"] for s in samples]
        originals = [bench._open_rgb(data, s["image_id"]) for s in samples]
        labels.extend(s["class_labels"].numpy() for s in samples)
        truths.extend({k: s["original_" + k].numpy() for k in ("boxes", "labels")} for s in samples)
        for cond in conditions:
            batch = []
            for s, im in zip(samples, originals):
                if cond == "clean":
                    batch.append(s["image"])
                    continue
                if cond == "dark":
                    changed = Image.fromarray(np.rint(np.asarray(im) * .5).astype(np.uint8))
                elif cond == "blur":
                    changed = im.filter(ImageFilter.GaussianBlur(radius=2))
                else:
                    changed = bench._corrupt(im, s["image_id"], cond)
                batch.append(bench._to_tensor(changed, s["geometry"]))
            outs = model(torch.stack(batch).cuda(), geos)
            items = model.heads.predict(outs, geos, class_threshold=cfg["class_threshold"],
                                        score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
            for i, (s, geo, item) in enumerate(zip(samples, geos, items)):
                obj = ev.rules.apply_selected(item, outs["segmentation"][i], geo, recipe)
                rec = acc[cond]
                rec["cls"].append(obj["class_present"].cpu().numpy())
                rec["pred"].append({k: obj[k].cpu().numpy() for k in ("boxes", "labels", "scores")})
                rec["cm"] += confusion_matrix([obj["mask"].cpu().numpy()], [s["original_mask"].numpy()])
        if start % 60 == 0:
            print("paired images", start + len(samples), "/", len(ids), flush=True)
    for cond, rec in acc.items():
        cm = rec["cm"]
        iou = cm.diagonal() / (cm.sum(1) + cm.sum(0) - cm.diagonal())
        f1 = macro_f1(rec["cls"], labels)
        ap = detection_map(rec["pred"], truths)[0]
        result["metrics_percent"][cond] = {k: float(v * 100) for k,v in
            [("macro_f1", f1), ("mAP50", ap), ("mIoU", iou.mean()), ("mean", (f1+ap+iou.mean())/3)]}
    print(json.dumps(result["metrics_percent"], indent=2), flush=True)
    original = list(result["metrics_percent"]["clean"].values())[:3]
    assert np.allclose(original, [92.6293, 80.0101, 83.0390], atol=.02, rtol=0), original
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
