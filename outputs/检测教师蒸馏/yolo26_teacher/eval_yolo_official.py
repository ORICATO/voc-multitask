"""Replay the archived VOC evaluation with the unmodified official COCO YOLO26l checkpoint."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

import eval_yolo as course
from compare_val315 import require, same_gt
from eval_full import metrics

OFFICIAL_SHA = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
FINETUNED_SHA = "a5e2e32d52170725f1b74f9335455f9e6631f4a0924a2a25315c49d7a7149cf6"
OFFICIAL_SOURCE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt"
PRIMARY = "official_coco80"
RESTRICTED = "official_voc20"
FINETUNED = "finetuned"
LABELS = {**course.LABEL, PRIMARY: "官方权重 · COCO 80 类预测后映射", RESTRICTED: "官方权重 · 限定 VOC 20 类候选",
          FINETUNED: "课程微调 YOLO26l"}
EXPECTED = {**course.EXPECTED, FINETUNED: (73.0929006790701, 362, 90, 27, 74)}
COCO_ALIASES = {"aeroplane": "airplane", "motorbike": "motorcycle", "diningtable": "dining table",
                "pottedplant": "potted plant", "sofa": "couch", "tvmonitor": "tv"}


def class_map(names):
    coco = [names[i] for i in range(len(names))]
    require(len(coco) == len(set(coco)) == 80, "Expected 80 distinct COCO model classes")
    indices = [coco.index(COCO_ALIASES.get(voc, voc)) for voc in course.CLASSES]
    require(indices == [4, 1, 14, 8, 39, 5, 2, 15, 56, 19, 60, 16, 17, 3, 0, 58, 18, 57, 6, 62],
            "Checkpoint names do not reproduce the canonical COCO to VOC mapping")
    return indices


def predictor_class(indices):
    import torch
    from ultralytics.models.yolo.detect import DetectionPredictor

    class DualReadout(DetectionPredictor):
        @staticmethod
        def get_obj_feats(feat_maps, idxs):
            return idxs

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            # Native NMS converts XYWH to XYXY in-place. Copy the restricted geometry before either pass.
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            require(not self.model.end2end and tuple(img.shape[2:]) == (832, 832) and
                    raw.ndim == 3 and raw.shape[1] == 84 and raw.dtype == torch.float32,
                    "Expected the original FP32 80-class one-to-many output")
            voc = raw[:, [0, 1, 2, 3, *[4+i for i in indices]], :]
            self._feats = True
            full = super().postprocess(preds, img, orig_imgs, **kwargs)
            subset = super().postprocess(voc, img, orig_imgs, **kwargs)
            require(len(full) == len(subset) == len(img), "YOLO skipped images")
            for i, (native, restricted) in enumerate(zip(full, subset)):
                for result, dense in ((native, raw), (restricted, voc)):
                    idx = result.feats.reshape(-1).long()
                    probs = dense[i, 4:].T[idx]
                    require(len(result.boxes) == len(idx) <= self.args.max_det and
                            (len(idx) > 0 or not bool((dense[i, 4:] > self.args.conf).any())),
                            "Native NMS ended before processing all images")
                    if len(idx):
                        score, cls = probs.max(1)
                        require(torch.equal(score, result.boxes.conf) and torch.equal(cls, result.boxes.cls.long())
                                and bool(torch.isfinite(probs).all()), "NMS candidate/class probability mismatch")
                    result.voc_probs = (probs[:, indices] if result is native else probs).cpu().tolist()
                    result.indices = idx.cpu().tolist()
                native.restricted = restricted
            return full

    return DualReadout


def readout(result, mapping):
    b = result.boxes.cpu()
    boxes = b.xyxy.numpy()
    require(np.isfinite(boxes).all() and (boxes[:, 2:] >= boxes[:, :2]).all(), "Invalid boxes")
    data = {"boxes": boxes.tolist(), "scores": b.conf.tolist(), "labels": b.cls.long().tolist()}
    # mapping translates model zero-based label -> course one-based label. Other COCO classes are excluded here.
    keep = [i for i, c in enumerate(data["labels"]) if c in mapping]
    pred = {k: [values[i] for i in keep] for k, values in data.items()}
    pred["labels"] = [mapping[c] for c in pred["labels"]]
    meta = {"source_candidate_indices": [result.indices[i] for i in keep],
            "voc_class_probabilities": [result.voc_probs[i] for i in keep]}
    return pred, meta, data


def forward(weights, paths, rows, batch, device):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.patches import imread

    require(ultralytics.__version__ == "8.4.30", "Expected ultralytics==8.4.30")
    require(weights.is_file() and course.sha(weights) == OFFICIAL_SHA, "Unexpected official YOLO26l checkpoint SHA")
    model = YOLO(str(weights), task="detect")
    model.model.eval().requires_grad_(False)
    voc_to_coco = class_map(model.names)
    native_map = {c: i + 1 for i, c in enumerate(voc_to_coco)}
    restricted_map = {i: i + 1 for i in range(20)}
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = predictor_class(voc_to_coco)
    for start in range(0, len(paths), batch):
        frames = []
        for path in paths[start:start+batch]:
            bgr = imread(str(path))
            require(bgr is not None, f"Could not decode {path}")
            frame = Image.fromarray(bgr[..., ::-1])
            frame.filename = str(path)
            frames.append(frame)
        out = model.predict(source=frames, predictor=predictor, device=device, batch=batch, verbose=False,
                            save=False, **course.CONFIG)
        require(len(out) == len(frames), "Missing YOLO output")
        for row, native in zip(rows[start:start+batch], out):
            require(Path(native.path).stem == row["id"] and list(native.orig_shape) == row["size"], "Wrong ID or shape")
            pred, meta, all80 = readout(native, native_map)
            pred20, meta20, _ = readout(native.restricted, restricted_map)
            row["predictions"][PRIMARY] = pred
            row["predictions"][RESTRICTED] = pred20
            row["official_candidate_data"] = {PRIMARY: meta, RESTRICTED: meta20}
            row["native_coco80"] = all80
        if start % (10*batch) == 0:
            print(f"OFFICIAL_EVAL {min(start+batch,len(paths))}/{len(paths)}", flush=True)
    return dict(ultralytics=ultralytics.__version__, torch=str(torch.__version__), device=str(model.predictor.device),
                device_name=(torch.cuda.get_device_name(model.predictor.device) if model.predictor.device.type == "cuda" else "CPU"),
                batch=batch, image_forwards=len(rows), precision="FP32", view="original", course_training_steps=0,
                jpeg_decoder="Ultralytics OpenCV imread", coco_classes=[model.names[i] for i in range(80)],
                voc_to_coco_id0= dict(zip(course.CLASSES, voc_to_coco)))


def attach_finetuned(rows, ledger):
    archived = course.read_rows(ledger, [r["id"] for r in rows], FINETUNED_SHA)
    for row, old in zip(rows, archived):
        require(row["size"] == old["size"] and same_gt(row["gt"], old["gt"]),
                f"Fine-tuned teacher ledger has different GT on {row['id']}")
        row["predictions"][FINETUNED] = old["pred"]


def score(rows, names, metric):
    models, matches = {}, {}
    for name in names:
        models[name], matches[name] = metrics(metric, rows, name, name, course.CLASSES)
        m = models[name]
        require([m[k+"_total"] for k in ("all", "tiny", "crowded")] == [676, 53, 164],
                f"Incorrect validation denominators for {name}")
        if name in EXPECTED:
            ap, *counts = EXPECTED[name]
            require(abs(m["map50"]-ap) < 1e-8 and [m[k] for k in ("TP","FP","tiny_hits","crowded_hits")] == counts,
                    f"Archived scores not reproduced for {name}")
    return models, matches


def pair_variant(rows, models, matches, variant, references):
    alias = course.NEW
    aligned = [{**r, "predictions": {**r["predictions"], alias: r["predictions"][variant]}} for r in rows]
    paired, events = course.pair(aligned, {**matches, alias: matches[variant]},
                                 {**models, alias: models[variant]}, references)
    for row in events:
        for field in ("hit", "pred_index", "score"):
            row[variant+"_"+field] = row.pop(alias+"_"+field)
    return paired, events


def write_rows(out, rows, events):
    ledger = out / "yolo26_official_predictions.jsonl.gz"
    tmp = ledger.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as f:
        for row in rows:
            compact = {k: row[k] for k in ("id", "size", "gt", "native_coco80", "official_candidate_data")}
            compact["predictions"] = {k: row["predictions"][k] for k in (PRIMARY, RESTRICTED)}
            f.write(json.dumps(compact, separators=(",", ":"), allow_nan=False)+"\n")
    tmp.replace(ledger)
    csv_path = out / "yolo26_official_instances.csv"
    tmp = csv_path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=events[0].keys())
        writer.writeheader()
        writer.writerows(events)
    tmp.replace(csv_path)
    return ledger, csv_path


def report(out, s):
    lines = ["# 官方 YOLO26l 权重在课程固定验证集上的检测成绩", "",
             "官方模型直接使用 COCO 预训练权重。主结果先执行 80 类预测、逐类 NMS 和每图最多 100 框的截断，再按名称映射并保留课程的 20 类。"
             "补充结果对同一次前向的 20 个对应类别概率先取最大值，再执行相同的 NMS 与截断。两种口径均在评分前固定。", "",
             "315 张原图均使用 832×832 输入、FP32、Ultralytics 8.4.30 的 one-to-many 检测头。"
             "候选置信度大于 0.05，NMS IoU 为 0.60。课程 mAP50 使用全部候选按类计算全点插值 AP 后取 20 类均值。"
             "固定阈值命中要求同类、分数至少 0.50、IoU 至少 0.50，按真值逐实例一对一匹配。", "",
             "| 模型 | 检测 mAP50（%） | 命中／676 | 极小／53 | 重叠／164 | 误报 | 漏报 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n, m in s["models"].items():
        lines.append(f"| {LABELS[n]} | {m['map50']:.4f} | {m['TP']} | {m['tiny_hits']} | {m['crowded_hits']} | {m['FP']} | {m['FN']} |")
    lines += ["", "极小目标面积低于图像面积的 1%。重叠目标与任一其他真值框的相交面积至少占自身的 50%。", "",
              "## 官方主结果与同一真值实例的配对变化", "",
              "| 参照 | mAP50 差（百分点） | 全部找回／丢失 | 极小找回／丢失 | 重叠找回／丢失 | 误报新增／消除 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for ref, p in s["paired"][PRIMARY].items():
        cells = [LABELS[ref], f"{p['delta_map50_pp']:+.4f}", *[f"{p[g]['gained']}／{p[g]['lost']}" for g in ("all","tiny","crowded")],
                 f"{p['fp']['added']}／{p['fp']['removed']}"]
        lines.append("| "+" | ".join(cells)+" |")
    c = s["candidate_counts"]
    lines += ["", f"主结果在全部验证图上保留了 {c['native_coco80']} 个 COCO 候选，其中 {c['primary_kept']} 个属于课程类别。"
              f"补充口径保留了 {c['restricted']} 个候选。课程微调模型复用前次验证的逐图输出。"
              "各类别 AP、两个口径的配对统计、验证 ID 和文件 SHA-256 均收录在 JSON 摘要中。", "",
              f"官方权重来源见 [Ultralytics v8.4.0 发布文件]({OFFICIAL_SOURCE})。"]
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(a):
    raw = a.raw_joint_ledger
    if raw is None and a.truth_ledger and a.truth_ledger.with_name("raw_base.jsonl.gz").is_file():
        raw = a.truth_ledger.with_name("raw_base.jsonl.gz")
    rows, refs = course.reference(a.split, a.prior_ledger, a.truth_ledger, raw)
    attach_finetuned(rows, a.finetuned_ledger)
    ids = [r["id"] for r in rows]
    paths, annotations = course.image_paths(a.data, ids)
    for row, path in zip(rows, paths):
        require(same_gt(row["gt"], course.image_gt(path, annotations, row["size"])), f"Different image GT: {row['id']}")
    runtime = forward(a.weights, paths, rows, a.batch, a.device)
    metric = course.metric_module(a.metric_code)
    names = [FINETUNED, *refs]
    models, matches = score(rows, [PRIMARY, RESTRICTED, *names], metric)
    pairs, events = pair_variant(rows, models, matches, PRIMARY, [RESTRICTED, *names])
    secondary, _ = pair_variant(rows, models, matches, RESTRICTED, names)
    a.output.mkdir(parents=True, exist_ok=True)
    ledger, instances = write_rows(a.output, rows, events)
    candidate_counts = dict(native_coco80=sum(len(r["native_coco80"]["boxes"]) for r in rows),
                            primary_kept=sum(len(r["predictions"][PRIMARY]["boxes"]) for r in rows),
                            restricted=sum(len(r["predictions"][RESTRICTED]["boxes"]) for r in rows))
    summary = dict(images=len(rows), instance_count=len(events), validation_ids=ids, ids_sha256=course.VAL_SHA,
                   primary=PRIMARY, secondary=RESTRICTED, runtime=runtime, protocol=course.CONFIG, classes=course.CLASSES,
                   candidate_counts=candidate_counts, weights_source=OFFICIAL_SOURCE, models=models,
                   paired={PRIMARY:pairs, RESTRICTED:secondary}, metadata=dict(coco_ids="0-based", course_labels="1-based",
                   pred_boxes="original image continuous xyxy", class_probabilities="VOC order, 20 independent sigmoid probabilities per retained candidate"),
                   hashes=dict(weights=OFFICIAL_SHA, split=course.sha(a.split), course_metrics=course.sha(metric.__file__),
                               finetuned_ledger=FINETUNED_SHA, prior=course.PRIOR_SHA, truth=course.TRUTH_SHA if a.truth_ledger else None,
                               raw_joint=course.RAW_JOINT_SHA if raw else None, ledger=course.sha(ledger), instances_csv=course.sha(instances)))
    report(a.output/"YOLO26l官方权重验证.md", summary)
    dest = a.output/"yolo26_official_summary.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(dest)
    print("OFFICIAL_EVAL_COMPLETE", {n:models[n]["map50"] for n in (PRIMARY,RESTRICTED,FINETUNED)},flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "split", "data", "prior-ledger", "finetuned-ledger", "output"):
        cli.add_argument("--"+k, type=Path, required=True)
    for k in ("truth-ledger", "raw-joint-ledger", "metric-code"):
        cli.add_argument("--"+k, type=Path)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--device", default="0")
    args = cli.parse_args()
    if args.batch < 1:
        cli.error("--batch must be positive")
    run(args)
