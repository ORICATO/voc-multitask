"""Verify the frozen external evaluator against six existing Cloud Studio course ledgers."""
import json
from pathlib import Path
import numpy as np
import torch

import evaluate11 as ev
from data import VOCMultiTask
from metrics import detection_map


@torch.inference_mode()
def check():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    base_reference = ev.PROJECT / "三任务综合优化_单次前向/权重编程消融实验/output/original_hold.jsonl"
    histories = {"original": base_reference, "edited": ev.SOURCE.parent / "seg_hold.jsonl"}
    historical = {k: [json.loads(z) for z in v.read_bytes().splitlines()[:6]] for k, v in histories.items()}
    ids = [r["id"] for r in historical["original"]]
    assert ids == [r["id"] for r in historical["edited"]]
    samples = list(VOCMultiTask(ev.PROJECT / "VOCdataset", ids, False, with_original=True))
    geos = [s["geometry"] for s in samples]
    model, edited, cfg, proto = ev.load_models()
    x = torch.stack([r["image"] for r in samples]).cuda().float()
    features = model.backbone(x)
    audit = dict(ids=ids, baseline_sha256=ev.BASE_SHA, reference_sha256={k:ev.sha(v) for k,v in histories.items()},
                 evaluator_sha256=ev.sha(ev.__file__), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cases={})
    for state, head in [("original", model.heads), ("edited", edited)]:
        outputs = head(features, geos)
        predictions = head.predict(outputs, geos, class_threshold=cfg["class_threshold"],
              score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
        rows = [{} for _ in samples]
        ev.evidence(rows, state, predictions, outputs, samples, geos, proto["recipe"])
        for mode, c, d, s in [("native", "native", "identity", "identity"), ("joint", "box_and_mask", "box_mask", "image_and_box")]:
            max_box = max_score = 0.
            differing_pixels = differing_classes = 0
            for row, old in zip(rows, historical[state]):
                new = row[state]
                assert new["box_class"] == old["box_classes"]
                max_box = max(max_box, np.abs(np.asarray(new["box"])-old["boxes"]).max(initial=0.))
                max_score = max(max_score, np.abs(np.asarray(new[mode]["scores"])-old["det"][d]).max(initial=0.))
                differing_classes += int(np.sum(np.asarray(new[mode]["cls"]) != old["cls"][c]))
                indices, vals = new[mode]["cm"]
                other_indices, other_vals = old["seg"][s]
                observed = np.zeros(441, int)
                reference = np.zeros(441, int)
                observed[indices] = vals
                reference[other_indices] = other_vals
                differing_pixels += int(np.abs(observed-reference).sum()//2)
            assert max_box < .001 and max_score < 2e-5 and differing_classes==0 and differing_pixels==0
            audit["cases"][state+"_"+mode] = dict(box_labels_match=True,max_box_abs_error_pixels=max_box,
                max_score_abs_error=max_score,classification_decision_differences=differing_classes,
                confusion_count_absolute_distance_divided_by_two=differing_pixels)
    rng = np.random.default_rng(42)
    truths, predictions, rankings = [], [], []
    for _ in range(25):
        boxes = rng.random((8, 4))*100
        boxes[:, 2:] += boxes[:, :2]
        gt = boxes[:2]
        predicted = np.vstack([boxes, gt[0], gt[0]])
        scores = np.round(rng.random(len(predicted)), 1)
        truths.append(dict(boxes=gt, labels=np.ones(len(gt))))
        predictions.append(dict(boxes=predicted, labels=np.ones(len(predicted)), scores=scores))
        rankings.extend(ev.detection_records(predicted,scores,1,gt,np.empty((0,4))))
    hits = np.array([v for _, v in sorted(rankings, key=lambda val: -val[0])])
    ap = ev.voc_ap(hits.cumsum()/50, hits.cumsum()/np.arange(1,len(hits)+1))
    assert ap == detection_map(predictions, truths, num_classes=1)[0]
    boxes = np.array([[0,0,10,10],[0,0,10,10],[35,35,40,40]], float)
    crowd = np.array([[20,20,50,50]], float)
    statuses = [v for _,v in ev.detection_records(boxes,np.array([.8,.7,.6]),1,boxes[:1],crowd)]
    assert statuses == [1,0,-1]
    audit.update(random_test_course_and_external_AP50=ap,crowd_test_expected_and_actual=statuses)
    return audit


if __name__ == "__main__":
    result = check()
    ev.save(Path(__file__).with_name("audit_inference.json"), result)
    print(json.dumps(result, indent=2))
