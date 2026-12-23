"""Check a deserialized course checkpoint through its packaged joint-prediction entry."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--vendor", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    entry = args.entry.resolve()
    source = project / "基线（不包括权重）/_train"
    sys.path.insert(0, str(source))
    if args.vendor:
        sys.path.insert(0, str(args.vendor.resolve()))
    sys.path.insert(0, str(entry.parent))
    from backbone import build_backbone
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads
    from data import VOCMultiTask
    from metrics import confusion_matrix

    spec = importlib.util.spec_from_file_location("package_predict_optimized", entry)
    packaged = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packaged)
    if Path(sys.modules["overall_rules"].__file__).resolve().parent != entry.parent:
        raise RuntimeError("Rule implementation was not imported from the extracted package")

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(ckpt["model"], strict=True)
    model = model.to(device).float().eval().requires_grad_(False)
    cfg = ckpt["args"]
    del ckpt
    ids = ["2010_001367", "2008_008362"]
    directory = project / "课程原图方法消融实验/含检测尺度的扩展消融/output"
    truth = {}
    with (directory/"seg_hold.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in ids:
                truth[row["id"]] = row
    ds = VOCMultiTask(project/"VOCdataset", ids, False, with_original=True)
    batch = [ds[i] for i in range(len(ids))]
    with torch.inference_mode():
        predictions = packaged.predict_optimized(model, torch.stack([s["image"] for s in batch]),
                                                 [s["geometry"] for s in batch], cfg)
    assert len(predictions) == len(ids)
    result = []
    for image_id, item, sample in zip(ids, predictions, batch):
        row = truth[image_id]
        np.testing.assert_array_equal(item["class_present"].cpu().numpy(), row["cls"]["box_and_mask"])
        expected_scores = np.asarray(row["det"]["box_mask"])
        order = np.argsort(-expected_scores, kind="stable")
        expected_boxes = np.asarray(row["boxes"])[order]
        expected_classes = np.asarray(row["box_classes"])[order]
        actual_boxes = item["boxes"].cpu().numpy()
        actual_classes = item["labels"].cpu().numpy()
        actual_scores = item["scores"].cpu().numpy()
        # Match each box within its species and a narrow coordinate tolerance; tiny FP32
        # changes can swap near-tied scores while the ranked values remain equivalent.
        np.testing.assert_allclose(actual_scores, expected_scores[order], rtol=0, atol=2e-5)
        avail = np.ones(len(order), dtype=bool)
        dx, dscores = [], []
        for box, category, confidence in zip(actual_boxes, actual_classes, actual_scores):
            candidates = np.flatnonzero(avail & (expected_classes==category) &
                                        (np.abs(expected_scores[order]-confidence) <= 2e-5))
            assert len(candidates), (image_id, int(category), float(confidence))
            distances = np.max(np.abs(expected_boxes[candidates] - box), axis=1)
            pos = int(candidates[np.argmin(distances)])
            err = float(np.min(distances))
            assert err <= 0.002, (image_id, int(category), err)
            avail[pos] = False
            dx.append(err)
            dscores.append(abs(float(confidence)-float(expected_scores[order][pos])))
        assert not np.any(avail)
        expected_cm = np.zeros(441, dtype=np.int64)
        inds, vals = row["seg"]["image_and_box"]
        expected_cm[inds] = vals
        cm = confusion_matrix([item["mask"].cpu().numpy()], [sample["original_mask"].numpy()])
        np.testing.assert_array_equal(cm, expected_cm.reshape(21,21))
        result.append(dict(id=image_id, classification_decisions=20, boxes=len(order),
                           max_box_error_pixels=max(dx, default=0), max_score_error=max(dscores, default=0),
                           exact_confusion_matrix=True))
    print(json.dumps(dict(strict_load=True, device=device, torch=str(torch.__version__), results=result)))


if __name__ == "__main__":
    main()
