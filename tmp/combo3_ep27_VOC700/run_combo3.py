import argparse
import csv
import hashlib
import io
import json
import math
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import scalar
from PIL import Image

from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.data import MEAN, STD, VOCMultiTask, split_ids
from voc_kd_inputs.metrics import detection_map, macro_f1, mean_iou
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.overall_rules import apply_cls, apply_seg, apply_selected, prepare
from voc_kd_inputs.voc_heads import ImageGeometry, MultiTaskHeads, VOC_CLASSES


CHECKPOINT = "INIT-KD-FULLNEW_ep27.pth"
SHA256 = "dfc08b9149253201bcd9e3b44c997d0212125d18810f2cde16c8aee491c2675c"
MODES = ("native", "joint")
JOINT = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}
SCORES = ("macro_f1", "mAP50", "mIoU", "mean")
DEFAULT_NMS_IOU = 0.50
DEFAULT_BOX_MASK_ALPHA = 0.50


def load_model(archive, device):
    with zipfile.ZipFile(archive) as source:
        member, = [name for name in source.namelist() if name.endswith("/" + CHECKPOINT)]
        raw = source.read(member)
        reference = next(name for name in source.namelist() if name.endswith("/scores/final_metrics.json"))
        published = json.loads(source.read(reference))["INIT-KD-FULLNEW"]
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the final delivery record")
    numpy_types = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType,
                   np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(numpy_types):
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state["epoch"] + 1 != 27:
        raise ValueError("Unexpected checkpoint epoch")
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to(device), published


def test_image(root, image_id):
    with Image.open(root / "test" / "test_images" / f"{image_id}.jpg") as source:
        image = source.convert("RGB")
    geo = ImageGeometry.letterbox((image.height, image.width))
    height, width = geo.resized_size
    left, top = geo.pad_xy
    canvas = np.zeros((*geo.canvas_size, 3), dtype=np.float32)
    pixels = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
    canvas[top:top + height, left:left + width] = pixels / 255.0
    return torch.from_numpy(((canvas - MEAN) / STD).transpose(2, 0, 1).copy()), geo


@torch.inference_mode()
def decode_predictions(model, outputs, geometry, *, nms_iou, box_mask_alpha):
    native = model.heads.predict(outputs, geometry, class_threshold=0.5,
                                 score_threshold=0.05, nms_iou=nms_iou)
    joint = []
    for item, seg, geo in zip(native, outputs["segmentation"], geometry, strict=True):
        if box_mask_alpha == .35:
            joint.append(apply_selected(item, seg, geo, JOINT))
            continue
        ctx = prepare(item, seg, geo)
        quality = (4 * ctx.support).clamp(max=1).sqrt()
        scores = item["scores"] * ((1 - box_mask_alpha) + box_mask_alpha * quality)
        joint.append({**item, "class_present": apply_cls(ctx, JOINT["cls"]), "scores": scores,
                      "mask": apply_seg(ctx, JOINT["seg"])})
    return {
        mode: [{key: item[key].cpu().numpy() for key in ("class_present", "boxes", "labels", "scores", "mask")}
               for item in items]
        for mode, items in zip(MODES, (native, joint), strict=True)
    }


@torch.inference_mode()
def predict(model, images, geometry, precision, *, nms_iou=.60, box_mask_alpha=.35):
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        outputs = model(images, geometry)
    return decode_predictions(model, outputs, geometry, nms_iou=nms_iou, box_mask_alpha=box_mask_alpha)


def xml_box(box, width, height):
    left, top, right, bottom = map(float, box)
    x1, y1 = max(1, math.floor(left) + 1), max(1, math.floor(top) + 1)
    x2, y2 = min(width, math.ceil(right)), min(height, math.ceil(bottom))
    if x1 < x2 and y1 < y2:
        return x1, y1, x2, y2
    return None


def export_image(folder, image_id, original_size, item):
    height, width = original_size
    if item["mask"].shape != (height, width) or item["mask"].dtype != np.uint8:
        raise ValueError(f"{image_id}: wrong mask size or dtype")
    Image.fromarray(item["mask"]).save(folder / "segmentation" / f"{image_id}.png")
    root = ET.Element("annotation")
    size = ET.SubElement(root, "size")
    for key, value in (("width", width), ("height", height), ("depth", 3)):
        ET.SubElement(size, key).text = str(value)
    omitted = 0
    for index in np.argsort(-item["scores"], kind="stable"):
        coords = xml_box(item["boxes"][index], width, height)
        if coords is None:
            omitted += 1
            continue
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = VOC_CLASSES[item["labels"][index] - 1]
        ET.SubElement(obj, "confidence").text = format(item["scores"][index], ".9g")
        box = ET.SubElement(obj, "bndbox")
        for key, value in zip(("xmin", "ymin", "xmax", "ymax"), coords, strict=True):
            ET.SubElement(box, key).text = str(value)
    ET.ElementTree(root).write(folder / "detection" / f"{image_id}.xml", encoding="utf-8", xml_declaration=True)
    return omitted


def evaluate(predictions, truth):
    result = {}
    cls, det, seg = truth
    for mode, records in predictions.items():
        f1 = macro_f1([item["class_present"] for item in records], cls)
        map50, aps = detection_map(records, det)
        miou, ious = mean_iou([item["mask"] for item in records], seg)
        result[mode] = {"macro_f1": f1, "mAP50": map50, "mIoU": miou,
                        "mean": (f1 + map50 + miou) / 3, "per_class_AP50": aps, "per_class_IoU": ious}
    return result


def read_test_truth(label_archive, ids):
    classes, detections, masks = [], [], []
    with zipfile.ZipFile(label_archive) as source:
        for name in VOC_CLASSES:
            pairs = [line.split() for line in source.read(f"Classification/{name}.txt").decode("utf-8-sig").splitlines()]
            if [image_id for image_id, _ in pairs] != ids:
                raise ValueError(f"Incorrect test ID order in {name} annotations")
            classes.append([int(value) for _, value in pairs])
        for image_id in ids:
            root = ET.fromstring(source.read(f"Annotations/{image_id}.xml"))
            boxes, labels = [], []
            for obj in root.findall("object"):
                box = obj.find("bndbox")
                xmin, ymin, xmax, ymax = (int(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax"))
                boxes.append((xmin - 1, ymin - 1, xmax, ymax))
                labels.append(VOC_CLASSES.index(obj.findtext("name")) + 1)
            detections.append({"boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4), "labels": np.array(labels)})
            with Image.open(io.BytesIO(source.read(f"SegmentationClass/{image_id}.png"))) as source_mask:
                masks.append(np.asarray(source_mask, dtype=np.uint8).copy())
    return np.array(classes).T, detections, masks


def infer(model, dataset, ids, args, device, destination=None):
    predictions = {mode: [] for mode in MODES}
    omitted = {mode: 0 for mode in MODES}
    start = time.monotonic()
    for offset in range(0, len(ids), args.batch):
        indices = range(offset, min(len(ids), offset + args.batch))
        samples = [dataset(i) for i in indices]
        images, geometry = zip(*samples, strict=True)
        batch = predict(model, torch.stack(images).to(device), geometry, args.precision,
                        nms_iou=args.nms_iou, box_mask_alpha=args.box_mask_alpha)
        for mode in MODES:
            predictions[mode].extend(batch[mode])
            if destination:
                folder = destination / mode / "predictions"
                for index, geo, item in zip(indices, geometry, batch[mode], strict=True):
                    omitted[mode] += export_image(folder, ids[index], geo.original_size, item)
        count = offset + len(samples)
        if offset == 0 or count == len(ids) or (offset // args.batch) % 8 == 7:
            label = "test" if destination else "validation"
            print(f"{label} {count}/{len(ids)} ({time.monotonic() - start:.1f}s)", flush=True)
    return predictions, omitted


def read_ids(path):
    return path.read_text(encoding="utf-8-sig").split()


def unit_interval(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise ValueError("the threshold or coefficient must be in [0, 1]")
    return value


def validation_reference(args, published):
    policy = (args.nms_iou, args.box_mask_alpha)
    if policy == (.60, .35):
        return "checkpoint publication", {
            mode: {k: published[mode]["f1" if k == "macro_f1" else k] for k in SCORES} for mode in MODES
        }
    if policy != (.50, .50):
        return None, None
    result_path = Path(__file__).resolve().parents[2] / "outputs" / "combo3_ep27_重复框复评" / "summary.json"
    if not result_path.exists():
        return None, None
    study = json.loads(result_path.read_text(encoding="utf-8"))
    if study["configuration"]["checkpoint_sha256"] != SHA256:
        raise ValueError("Validation reference belongs to a different checkpoint")
    return "locked hard050 validation", {
        row["mode"]: {k: row[k] for k in SCORES} for row in study["validation"] if row["recipe"] == "hard050"
    }


def main(args):
    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"Runtime: {torch.__version__}; {torch.cuda.get_device_name(device)}; {args.precision}", flush=True)
    model, published = load_model(args.checkpoint, device)
    print(f"Strict load passed: {CHECKPOINT}, SHA-256 {SHA256}", flush=True)
    policy = {"nms_iou": args.nms_iou, "box_mask_alpha": args.box_mask_alpha}
    print(f"Inference policy: {policy}", flush=True)

    args.scratch.mkdir(parents=True, exist_ok=True)
    tag = args.precision if (args.nms_iou, args.box_mask_alpha) == (.60, .35) else (
        f"{args.precision}_nms{args.nms_iou}_mask{args.box_mask_alpha}"
    )
    evidence_path = args.scratch / f"validation_{tag}.json"
    reference_name, reference = validation_reference(args, published)
    if args.stage in ("all", "validation"):
        val_ids = split_ids(args.dataset)[1]
        if val_ids != read_ids(args.val_ids) or len(val_ids) != 315:
            raise ValueError("Unexpected validation split")
        val_dataset = VOCMultiTask(str(args.dataset), val_ids, train=False, with_original=True)
        classes, detections, masks = [], [], []

        def val_item(index):
            record = val_dataset[index]
            classes.append(record["class_labels"].numpy())
            detections.append({"boxes": record["original_boxes"].numpy(), "labels": record["original_labels"].numpy()})
            masks.append(record["original_mask"].numpy())
            return record["image"], record["geometry"]

        predictions, _ = infer(model, val_item, val_ids, args, device)
        val = {"images": len(val_ids), **evaluate(predictions, (classes, detections, masks))}
        del predictions, classes, detections, masks
        val["policy"] = policy
        val["reference_name"] = reference_name
        val["reference"] = reference
        if reference is not None:
            val["difference"] = {mode: {k: val[mode][k] - reference[mode][k] for k in SCORES} for mode in MODES}
            val["matched"] = max(abs(d) for side in val["difference"].values() for d in side.values()) <= 0.001
        evidence_path.write_text(json.dumps(val, indent=2), encoding="utf-8")
        print("Validation:", {mode: {k: val[mode][k] for k in SCORES} for mode in MODES}, flush=True)
        if reference is not None:
            print(f"Validation vs. {reference_name}:", val["difference"], flush=True)
    else:
        val = json.loads(evidence_path.read_text(encoding="utf-8"))
    if val.get("matched") is False:
        raise RuntimeError(f"Validation differs from its reference by over 0.001; see {evidence_path}")
    if args.stage == "validation":
        return

    ids = read_ids(args.dataset / "split_test.txt")
    with zipfile.ZipFile(args.labels) as source:
        label_ids = source.read("split_test.txt").decode("utf-8-sig").split()
    if ids != label_ids or len(ids) != 700 or len(set(ids)) != 700:
        raise ValueError("Unexpected test split")
    if args.output.exists():
        raise FileExistsError(args.output)
    staging = Path(tempfile.mkdtemp(prefix="delivery-", dir=args.scratch))
    for mode in MODES:
        for task in ("classification", "detection", "segmentation"):
            (staging / mode / "predictions" / task).mkdir(parents=True)
    predictions, omitted = infer(model, lambda i: test_image(args.dataset, ids[i]), ids, args, device, staging)
    for mode, records in predictions.items():
        folder = staging / mode / "predictions" / "classification"
        for cls, name in enumerate(VOC_CLASSES):
            lines = [f"{image_id}  1\n" if item["class_present"][cls] else f"{image_id} -1\n"
                     for image_id, item in zip(ids, records, strict=True)]
            (folder / f"{name}_predictions.txt").write_text("".join(lines), encoding="utf-8", newline="\n")

    test = evaluate(predictions, read_test_truth(args.labels, ids))
    with (staging / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("mode", "images", *SCORES))
        writer.writeheader()
        for mode in MODES:
            writer.writerow({"mode": mode, "images": len(ids), **{key: test[mode][key] for key in SCORES}})
    evidence = {"checkpoint": CHECKPOINT, "epoch": 27, "sha256": SHA256, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device), "precision": args.precision, "joint_rules": JOINT,
                "inference_policy": policy,
                "validation": val, "test": {"images": len(ids), **test}, "xml_omitted_small_boxes": omitted,
                "test_reference": "VOC2012 supplementary labels provided in VOC700训练集.zip"}
    (staging / "metrics.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    staging.rename(args.output)
    print("Test:", {mode: {k: test[mode][k] for k in SCORES} for mode in MODES}, flush=True)
    print("XML small-box omissions:", omitted, flush=True)
    print(f"Output: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name in ("dataset", "checkpoint", "labels", "val-ids", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--stage", choices=("all", "validation", "test"), default="all")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--nms-iou", type=unit_interval, default=DEFAULT_NMS_IOU,
                        help="same-class IoU threshold before joint rescoring")
    parser.add_argument("--box-mask-alpha", type=unit_interval, default=DEFAULT_BOX_MASK_ALPHA,
                        help="joint mask support score weight")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    main(args)
