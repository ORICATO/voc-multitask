"""Cache original/flip official-COCO YOLO26l outputs for selective FCOS distillation."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
PILOT = Path(os.environ.get("VOC_PILOT", HERE.parent))
YCODE = Path(os.environ.get("YOLO_TEACHER_CODE", HERE.parent / "yolo26_teacher"))
sys.path[:0] = [str(YCODE), str(PILOT)]
project = Path(os.environ.get("VOC_PROJECT", Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))
for path in (project/"基线（不包括权重）/_train", Path(os.environ.get("WSP_BASE_CODE", project)).parent/"_train"):
    if path.is_dir():
        sys.path.append(str(path))

import eval_yolo as course
import eval_yolo_official as official
import evidence
from compare_val315 import require, SPLIT_SHA
from voc_heads.assignment import DEFAULT_BOUNDARIES

VIEWS = ("original", "flip")


def check_time(deadline):
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("Teacher cache deadline reached")


def split_ids(path):
    split = json.loads(path.read_bytes())
    ids, val = split["train"], split["validation"]
    require(course.sha(path) == SPLIT_SHA and len(set(ids)) == len(ids) == 1258 and len(set(val)) == 315
            and course.id_hash(ids) == course.TRAIN_SHA and course.id_hash(val) == course.VAL_SHA
            and not set(ids).intersection(val), "Incorrect course training split, order, or overlap")
    return ids


def make_predictor(voc_to_coco):
    from ultralytics.models.yolo.detect import DetectionPredictor

    class LogitPredictor(DetectionPredictor):
        @staticmethod
        def get_obj_feats(_feats, idxs):
            return idxs

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            require(isinstance(preds, (tuple, list)) and len(preds) == 2 and isinstance(preds[1], dict),
                    "Raw PyTorch one-to-many head outputs are required")
            raw, head = preds
            logit = head["scores"]
            require(not self.model.end2end and tuple(img.shape[2:]) == (832, 832)
                    and raw.ndim == 3 and raw.shape[1] == 84 and logit.shape == raw[:, 4:].shape
                    and raw.dtype == logit.dtype == torch.float32, "Unexpected raw score or input shape/dtype")
            batch_no = getattr(self, "batch_no", 0)
            self.batch_no = batch_no+1
            reference = None
            if batch_no < 2:
                # First original+flip batches also go through the unmodified stock decoder. The
                # clone is essential because classwise NMS rewrites the input box coordinates.
                self._feats = None
                reference = super().postprocess(raw.clone(), img, orig_imgs, **kwargs)
            self._feats = True
            full = super().postprocess(preds, img, orig_imgs, **kwargs)
            require(len(full) == len(img), "YOLO skipped images")
            for i, result in enumerate(full):
                b = result.boxes
                idx = result.feats.reshape(-1).long()
                require(len(idx) == len(b) <= self.args.max_det and
                        (len(b) > 0 or not bool((raw[i,4:] > self.args.conf).any())),
                        "Incomplete NMS candidate set")
                if reference is not None:
                    require(torch.equal(b.data, reference[i].boxes.data), "Stock 80-class NMS parity failed")
                p = raw[i,4:].T[idx]
                z = logit[i].T[idx]
                max_error = 0.
                if len(idx):
                    sc, cl = p.max(1)
                    require(torch.equal(sc, b.conf) and torch.equal(cl, b.cls.long()) and
                            bool(torch.isfinite(z).all()), "NMS points to different candidate scores or classes")
                    recovered = z.sigmoid()
                    torch.testing.assert_close(recovered, p, atol=1e-7, rtol=2e-6)
                    max_error = float((recovered-p).abs().max())
                result.pre_sigmoid_voc = z[:, voc_to_coco].cpu()
                result.full_source_indices = idx.cpu()
                result.qa_parity = reference is not None
                result.qa_max_error = max_error
            return full

    return LogitPredictor


def to_original(boxes, width, flip):
    if not flip:
        return boxes
    restored = boxes.copy()
    restored[:, [0,2]] = width-boxes[:, [2,0]]
    return restored


def cache_view(result, view, size, mapping):
    b = result.boxes.cpu()
    boxes, h, w = b.xyxy.numpy(), *size
    require(np.isfinite(boxes).all() and (boxes[:, 2:] >= boxes[:, :2]).all() and
            (boxes >= 0).all() and (boxes <= [w,h,w,h]).all(), "Invalid native output box")
    restored = to_original(boxes, w, view == "flip")
    np.testing.assert_allclose(to_original(restored,w,view=="flip"), boxes, atol=1.e-4, rtol=0)
    labels = b.cls.long().tolist()
    scores = b.conf.tolist()
    # Apply score >=.50 only after full 80-class NMS/top-100, strictly preserving native candidate order.
    keep = [i for i, c in enumerate(labels) if c in mapping and scores[i] >= .50]
    logit = result.pre_sigmoid_voc[keep].reshape(-1,20)
    voc = [mapping[labels[i]] for i in keep]
    if keep:
        target_prob = logit[torch.arange(len(keep)), torch.tensor(voc)-1].sigmoid()
        torch.testing.assert_close(target_prob, b.conf[keep], atol=1e-7, rtol=2e-6)
    return dict(boxes=restored[keep].tolist(), labels=voc, scores=[scores[i] for i in keep],
                logits=logit.tolist(), coco_labels=[labels[i] for i in keep],
                source_candidate_indices=result.full_source_indices[keep].tolist())


def load_images(ids, paths, annotations):
    from ultralytics.utils.patches import imread
    samples, decoded = [], []
    for iid, path in zip(ids, paths, strict=True):
        pixels = imread(str(path))
        require(pixels is not None and path.stem == iid, f"Could not decode {iid}")
        size = list(pixels.shape[:2])
        gt = course.image_gt(path, annotations, size)
        boxes = torch.tensor(gt["boxes"],dtype=torch.float32).reshape(-1,4)
        h,w = size
        require(bool((boxes[:,2:] > boxes[:,:2]).all()) and bool((boxes >= 0).all()) and
                bool((boxes <= torch.tensor([w,h,w,h])).all()), f"Invalid VOC GT on {iid}")
        samples.append(dict(image_id=iid, original_size=size, original_boxes=boxes,
                            original_labels=torch.tensor(gt["labels"],dtype=torch.long)))
        decoded.append(pixels)
    return samples, decoded


def initialize(weights):
    import ultralytics
    from ultralytics import YOLO
    require(ultralytics.__version__ == "8.4.30" and weights.is_file() and course.sha(weights) == official.OFFICIAL_SHA,
            "Expected untouched official YOLO26l checkpoint and ultralytics==8.4.30")
    model = YOLO(str(weights), task="detect")
    model.model.eval().requires_grad_(False)
    indices = official.class_map(model.names)
    return model, make_predictor(indices), {c:i+1 for i,c in enumerate(indices)}


@torch.inference_mode()
def batch_rows(model, predictor, mapping, samples, decoded, paths, batch, device):
    views = {}
    checked = {}
    for view in VIEWS:
        frames = []
        for pixels, path in zip(decoded, paths, strict=True):
            # Flip original image content before standard square letterboxing. Keep JPEG IDs intact.
            frame = Image.fromarray(pixels[:, ::-1 if view=="flip" else 1, ::-1])
            frame.filename = str(path)
            frames.append(frame)
        output = model.predict(source=frames, predictor=predictor, device=device, batch=batch,
                               verbose=False, save=False, **course.CONFIG)
        require(len(output)==len(samples), "Missing YOLO output")
        views[view] = []
        checked[view] = {"parity_images":0, "native_boxes_checked":0, "max_sigmoid_abs_error":0.}
        for sample, result in zip(samples, output, strict=True):
            require(Path(result.path).stem == sample["image_id"] and
                    list(result.orig_shape)==sample["original_size"], "Wrong source image or shape")
            record = cache_view(result, view, sample["original_size"], mapping)
            views[view].append(record)
            qa = checked[view]
            qa["parity_images"] += int(result.qa_parity)
            qa["native_boxes_checked"] += len(result.boxes) if result.qa_parity else 0
            qa["max_sigmoid_abs_error"] = max(qa["max_sigmoid_abs_error"], result.qa_max_error)
    rows = [evidence._instance_row(s, {v: views[v][i] for v in VIEWS}, DEFAULT_BOUNDARIES)
            for i,s in enumerate(samples)]
    return rows, checked


def summary(rows):
    by_view = {v: dict(retained_boxes=0,teacher_hits=0,target_teacher_hits=0) for v in VIEWS}
    out = dict(images=len(rows),gt=0,tiny_gt=0,crowded_gt=0,tiny_and_crowded_gt=0,target_gt=0,by_view=by_view)
    for r in rows:
        tiny,crowd = course.subset_flags(r["gt"]["boxes"],r["size"])
        out["gt"] += len(tiny)
        out["tiny_gt"] += int(tiny.sum())
        out["crowded_gt"] += int(crowd.sum())
        out["tiny_and_crowded_gt"] += int((tiny&crowd).sum())
        out["target_gt"] += int((tiny|crowd).sum())
        for v in VIEWS:
            p = r["views"][v]
            matches = evidence.match_instances(p,r["gt"])
            require(all(obj["matches"][v] == matches.get(i) for i,obj in enumerate(r["instances"])),
                    "Instance matches cannot be replayed")
            by_view[v]["retained_boxes"] += len(p["labels"])
            by_view[v]["teacher_hits"] += len(matches)
            by_view[v]["target_teacher_hits"] += sum(bool(tiny[j] or crowd[j]) for j in matches)
    return out


def run(a):
    require(a.batch > 0, "Batch must be positive")
    ids = split_ids(a.split)
    paths, annotations = course.image_paths(a.dataset, ids)
    require(annotations is not None and len(paths)==1258, "--dataset must be the course VOCdataset with training XML")
    source = dict(teacher_sha256=official.OFFICIAL_SHA, weights_sha256=official.OFFICIAL_SHA,
                  split_sha256=SPLIT_SHA, ids_sha256=course.TRAIN_SHA, code_sha256=course.sha(Path(__file__)),
                  yolo_helpers_sha256=course.sha(official.__file__), evidence_sha256=course.sha(evidence.__file__),
                  dataset=str(a.dataset.resolve()), images=1258, ultralytics="8.4.30", torch=str(torch.__version__),
                  batch=a.batch, device=a.device, protocol=course.CONFIG, method=official.PRIMARY)
    root = a.output
    root.mkdir(parents=True,exist_ok=True)
    ledger, receipt = root/"teacher_cache.jsonl.gz", root/"teacher_cache.json"
    require(course.sha(a.weights)==official.OFFICIAL_SHA,"Incorrect teacher weights")
    if receipt.is_file() and ledger.is_file():
        old = json.loads(receipt.read_bytes())
        if old.get("source")==source and old.get("qa",{}).get("passed") and old.get("ledger_sha256")==course.sha(ledger):
            print("TEACHER_CACHE_REUSED",ledger,flush=True)
            return old
    check_time(a.deadline_unix)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, predictor, mapping = initialize(a.weights)
    rows = []
    parity, native_boxes, errors = ({v:0 for v in VIEWS} for _ in range(3))
    for start in range(0,len(ids),a.batch):
        check_time(a.deadline_unix)
        section = paths[start:start+a.batch]
        samples, decoded = load_images(ids[start:start+a.batch],section,annotations)
        chunk, checked = batch_rows(model,predictor,mapping,samples,decoded,section,a.batch,a.device)
        rows.extend(chunk)
        for v in VIEWS:
            parity[v] += checked[v]["parity_images"]
            native_boxes[v] += checked[v]["native_boxes_checked"]
            errors[v] = max(errors[v],checked[v]["max_sigmoid_abs_error"])
        if start % (10*a.batch)==0:
            print("TEACHER_CACHE_PROGRESS",len(rows),len(ids),flush=True)
    del model
    gc.collect()
    require([r["id"] for r in rows]==ids,"Incomplete or reordered training cache")
    stats = summary(rows)
    require([stats[k] for k in ("images","gt","tiny_gt","crowded_gt","tiny_and_crowded_gt","target_gt")]
            == [1258,2620,237,634,79,792], "GT counts differ from the selective training protocol")
    require(all(parity[v]==min(len(ids),a.batch) and native_boxes[v]>0 for v in VIEWS),"Missing genuine native parity QA")
    check_time(a.deadline_unix)
    evidence._save_rows(ledger,rows)
    result = dict(source=source, stats=stats, ledger_sha256=course.sha(ledger),
                  qa=dict(passed=True,native_parity_by_view=parity,native_boxes_compared_by_view=native_boxes,
                          max_sigmoid_abs_error_by_view=errors, all_view_logits_verified=True, flip_inverse_roundtrip=True,
                          stock_NMS_on_first_batch_original_and_flip=True),
                  views_per_image=2, image_forwards=2*len(ids), voc_class_order=course.CLASSES,
                  logit_source="Ultralytics Detect.forward_head()['scores'], pre-sigmoid at native NMS source index",
                  cache_score_min=.5, boxes_format="unflipped original image continuous XYXY", coco_labels_base=0,
                  labels_base=1, matcher_conf_min=.5, matcher_iou_min=.5)
    tmp = receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(receipt)
    print("TEACHER_CACHE_COMPLETE",receipt,result["ledger_sha256"],stats,flush=True)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("weights","split","dataset","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--device",default="0")
    cli.add_argument("--batch",type=int,default=4)
    cli.add_argument("--deadline-unix",type=float)
    run(cli.parse_args())
