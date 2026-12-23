"""Reproduce the paired joint masks and measure which class or object changed."""
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import scalar
from PIL import Image

from run_combo3 import SHA256, load_model
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import box_iou, confusion_matrix
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads, VOC_CLASSES


ROOT = Path(__file__).resolve().parents[2]
COURSE = Path(r"大作业")
E27_ARCHIVE = Path(r"大作业/最终交付.zip")
E21_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
SAVED = ROOT / "outputs" / "E21与E27_315验证逐图对照"
TEMP = Path(__file__).resolve().parent
DEVICE = torch.device("cuda")


def original_e21():
    checkpoint = ROOT / "tmp" / "epoch21_cloud_review" / "best_epoch21_model.pth"
    with checkpoint.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == E21_SHA
    allowed = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType,
               np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["epoch"] == 20
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to(DEVICE)


def segmentation_class_info(mask, truth):
    matrix = confusion_matrix([mask], [truth])
    its = matrix.diagonal()
    unions = matrix.sum(0) + matrix.sum(1) - its
    values = {}
    for c in range(1, 21):
        if not unions[c]:
            continue
        values[VOC_CLASSES[c - 1]] = {
            "iou": float(its[c] / unions[c]), "true_pixels": int(matrix[c].sum()),
            "pred_pixels": int(matrix[:, c].sum()), "tp": int(its[c]),
            "fp": int(matrix[:, c].sum() - its[c]), "fn": int(matrix[c].sum() - its[c]),
        }
    return values


def object_proposals(prediction, truth):
    overlap = box_iou(prediction["boxes"], truth["boxes"])
    result = []
    for j, label in enumerate(truth["labels"]):
        found = (prediction["labels"] == label) & (overlap[:, j] >= .50)
        if found.any():
            idx = np.flatnonzero(found)[np.argmax(prediction["scores"][found])]
            result.append({"score": float(prediction["scores"][idx]), "iou": float(overlap[idx, j])})
        else:
            result.append(None)
    return result


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models = {"E21": original_e21(), "E27": load_model(E27_ARCHIVE, DEVICE)[0]}
    print("Both checkpoint hashes verified.", flush=True)
    checks = {"E21": E21_SHA, "E27": SHA256}
    previous = runpy.run_path(
        str(ROOT / "tmp" / "E21与E27_315验证逐图对照" / "paired_compare.py"),
        init_globals={"ROOT": ROOT, "COURSE": COURSE, "MODELS": models, "CHECKPOINTS": checks},
    )
    _, ids = split_ids(COURSE / "VOCdataset")
    saved = {r["image_id"]: r for r in json.loads((SAVED / "cases.json").read_text(encoding="utf-8"))}
    assert len(set(ids)) == len(saved) == 315 and set(ids) == set(saved)
    dataset = VOCMultiTask(str(COURSE / "VOCdataset"), ids, train=False, canvas=512, with_original=True)
    result = {}
    masks = TEMP / "masks"
    for name in models:
        (masks / name).mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(ids), 4):
        steps = [dataset[i] for i in range(offset, min(offset + 4, len(ids)))]
        images = torch.stack([row["image"] for row in steps]).to(DEVICE)
        geos = [row["geometry"] for row in steps]
        outputs = {name: previous["infer"](model, images, geos)["joint"] for name, model in models.items()}
        for i, sample in enumerate(steps):
            image_id = sample["image_id"]
            original = saved[image_id]["joint"]
            truth = {"class_labels": sample["class_labels"].numpy(),
                     "detection": {"boxes": sample["original_boxes"].numpy(), "labels": sample["original_labels"].numpy()},
                     "mask": sample["original_mask"].numpy()}
            result[image_id] = {}
            for name in models:
                predicted = outputs[name][i]
                case = previous["score_case"](predicted, truth)
                assert case["classification"] == original[name]["classification"]
                assert case["detection"]["matched_targets"] == original[name]["detection"]["matched_targets"]
                assert case["detection"]["fp"] == original[name]["detection"]["fp"]
                assert case["segmentation"] == original[name]["segmentation"]
                result[image_id][name] = {
                    "class_masks": segmentation_class_info(predicted["mask"], truth["mask"]),
                    "best_box_by_target": object_proposals(predicted, truth["detection"]),
                }
                Image.fromarray(predicted["mask"]).save(masks / name / f"{image_id}.png")
        if (offset // 4 + 1) % 16 == 0 or offset + len(steps) == len(ids):
            print(f"Actual masks and box evidence verified: {offset+len(steps)}/315", flush=True)
    pending = TEMP / "diagnostic.tmp"
    pending.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(TEMP / "diagnostic.json")


if __name__ == "__main__":
    main()
