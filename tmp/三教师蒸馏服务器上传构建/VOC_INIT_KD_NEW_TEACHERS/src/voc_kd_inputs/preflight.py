"""Audit the server assets, strictly load both packed teachers and optionally score them."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

from .feature_geometry import sample_teacher
from .metrics import macro_f1, mean_iou
from .teachers import BUNDLE, digest, load_teacher, read_protocol, teacher_features
from .voc_heads.geometry import ImageGeometry, VOC_CLASSES


def read_split(path, protocol):
    split = json.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("train", "validation"):
        ids = split[name]
        expected = protocol["split"][name]
        normalized = ("\n".join(ids) + "\n").encode()
        if (len(ids) != expected["count"] or len(set(ids)) != len(ids)
                or hashlib.sha256(normalized).hexdigest() != expected["sha256"]):
            raise ValueError(f"{name} IDs or their order differ from IK29")
    if set(split["train"]) & set(split["validation"]):
        raise ValueError("The training and validation IDs overlap")
    return split


def audit_dataset(root, split, protocol):
    train_and_val = set(split["train"]) | set(split["validation"])
    roster = (root / "split_trainval.txt").read_text(encoding="utf-8-sig").split()
    blind = (root / "split_test.txt").read_text(encoding="utf-8-sig").split()
    if len(roster) != len(train_and_val) or set(roster) != train_and_val:
        raise ValueError("Dataset trainval roster differs from IK29")
    blind_count = protocol["split"]["blind_count"]
    if len(blind) != blind_count or len(set(blind)) != blind_count or train_and_val & set(blind):
        raise ValueError("The blind list has invalid IDs or overlaps with training/validation")


def read_class_labels(root, validation):
    labels = np.empty((len(validation), len(VOC_CLASSES)), dtype=np.int8)
    for column, name in enumerate(VOC_CLASSES):
        path = root / "trainval" / "trainval_classification" / f"{name}_trainval.txt"
        rows = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        by_id = {image_id: int(value) for image_id, value in rows}
        if len(by_id) != len(rows) or not set(by_id.values()).issubset({-1, 0, 1}):
            raise ValueError(f"Invalid course classification labels in {path}")
        labels[:, column] = [by_id[image_id] for image_id in validation]
    return labels


@torch.inference_mode()
def evaluate(model, dataset, validation, batch):
    base = dataset / "trainval"
    predicted, masks = [], []
    for offset in range(0, len(validation), batch):
        ids = validation[offset:offset + batch]
        images = []
        for image_id in ids:
            with Image.open(base / "trainval_images" / f"{image_id}.jpg") as frame:
                images.append(frame.convert("RGB"))
        logits, _, geometry = teacher_features(model, images)
        if model.task == "classification":
            predicted.extend(logits.float().sigmoid().cpu().numpy())
        else:
            for image_id, output, geo in zip(ids, logits, geometry, strict=True):
                with Image.open(base / "trainval_segmentations" / f"{image_id}.png") as truth:
                    mask = np.array(truth, dtype=np.uint8)
                if mask.shape != geo.original_size or not ((mask <= 20) | (mask == 255)).all():
                    raise ValueError(f"Invalid mask and image geometry for {image_id}")
                restored = interpolate(output[None].float(), size=geo.original_size, mode="bilinear",
                                       align_corners=False)[0]
                predicted.append(restored.argmax(dim=0).to(torch.uint8).cpu().numpy())
                masks.append(mask)
    if model.task == "classification":
        return macro_f1(np.stack(predicted), read_class_labels(dataset, validation), threshold=.50)
    value, _ = mean_iou(predicted, masks, num_classes=21, ignore=255)
    return value


def test_geometry():
    student = ImageGeometry.letterbox((513, 1000), flipped=True)
    same = ImageGeometry((513, 1000), (512, 512), (512, 512), (0, 0), True)
    reverse = ImageGeometry((513, 1000), (512, 512), (512, 512), (0, 0), False)
    if student.pad_xy != (0, 124) or student.resized_size != (263, 512):
        raise AssertionError("Expected asymmetric vertical padding in the probe")
    points = torch.tensor([[192., 255.5], [192., 12.]])
    coords = torch.arange(128, dtype=torch.float32) * 4 + 2
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    features = torch.stack((x, y))
    for teacher, expected_x in ((same, 192.), (reverse, 320.)):
        sampled, keep = sample_teacher(features, points, student, teacher)
        if keep.tolist() != [True, False]:
            raise AssertionError("Letterbox padding was not excluded")
        torch.testing.assert_close(sampled, torch.tensor([[expected_x, 256.]]))
    square = ImageGeometry.letterbox((512, 512))
    sampled, keep = sample_teacher(features, torch.tensor([[2., 2.], [510., 510.]]), square, square)
    if not keep.all().item():
        raise AssertionError("A valid square point was lost")
    torch.testing.assert_close(sampled, torch.tensor([[2., 2.], [510., 510.]]))


def teacher_probe(model):
    pixels = np.arange(513 * 1000 * 3, dtype=np.int32).astype(np.uint8).reshape((513, 1000, 3))
    probe = Image.fromarray(pixels)
    logits, features, geometry = teacher_features(model, (probe, probe), (False, True))
    expected = ((2, 20), (2, 1536)) if model.task == "classification" else ((2, 21, 128, 128), (2, 128, 128, 128))
    if ((tuple(logits.shape), tuple(features.shape)) != expected or model.training
            or any(t.requires_grad for t in model.parameters())
            or not torch.isfinite(logits).all().item() or not torch.isfinite(features).all().item()
            or [view.flipped for view in geometry] != [False, True]):
        raise ValueError(f"Incompatible {model.task} teacher output or feature")
    return {"logits_shape": list(logits.shape), "feature_shape": list(features.shape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--split", type=Path, help="Original server split.json, ordered train and validation lists")
    parser.add_argument("--student-backbone", type=Path, help="Original ConvNeXt V2-Base safetensors")
    parser.add_argument("--dataset", type=Path, help="Server VOCdataset directory, enables 315-image evaluation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch < 1 or (args.dataset and not args.split):
        parser.error("Use a positive batch size and supply --split when evaluating a dataset")
    protocol = read_protocol(args.bundle)
    split = read_split(args.split, protocol) if args.split else None
    if args.student_backbone and digest(args.student_backbone) != protocol["student"]["backbone_sha256"]:
        raise ValueError("The pre-trained student backbone SHA-256 differs from the accepted INIT start")
    if args.dataset:
        audit_dataset(args.dataset, split, protocol)
    if digest(Path(__file__).with_name("metrics.py")) != protocol["scoring"]["metrics_sha256"]:
        raise ValueError("The packaged course scoring source changed")
    test_geometry()
    device = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    print(json.dumps({"device": device, "split_verified": split is not None, "geometry_verified": True,
                      "student_backbone_verified": args.student_backbone is not None}), flush=True)
    for task in ("classification", "segmentation"):
        model = load_teacher(task, device=device, bundle=args.bundle)
        proof = teacher_probe(model)
        record = protocol["teachers"][task]
        proof.update({"task": task, "epoch": record["epoch"], "strict_load": True,
                      "sha256": record["sha256"], "reference": record["validation"]})
        if args.dataset:
            score = evaluate(model, args.dataset, split["validation"], args.batch)
            proof.update({"images": len(split["validation"]), "score": score,
                          "difference_pp": (score - record["validation"]["score"]) * 100})
        print(json.dumps(proof, allow_nan=False), flush=True)
        del model
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
