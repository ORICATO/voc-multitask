"""Evaluate original ConvNeXt V2 and SegFormer heads on one fixed VOC roster."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
COURSE = HERE.parent / "INIT-KD_ep29_提交分优化" / "course"
DEPS = WORKSPACE / "tmp" / "teacher_voc_official_deps"
TIMM = WORKSPACE / "tmp" / "clean_plant3_local_replay" / "vendor"
sys.path[:0] = [str(COURSE), str(DEPS), str(TIMM)]

import numpy as np
from PIL import Image
import torch

from data import load_classification
from metrics import confusion_matrix, macro_f1, mean_iou
from projection import IMAGE_GROUPS, SEG_GROUPS, VOC, map_ade_mask, project_imagenet, restore_segmentation

META_NAME = "convnextv2_large_22k_384_ema.pt"
META_URL = f"https://dl.fbaipublicfiles.com/convnext/convnextv2/im22k/{META_NAME}"
META_SHA = "f754bbbf71ead9ef15fa74b8e852ec7f3a4587c6b4e9ecab0f1e7fe7a401f6db"
SEG_REPO = "nvidia/segformer-b4-finetuned-ade-512-512"
SEG_REVISION = "2641fd1e2893964d8d473d8cf65a906cb0bff071"
SEG_SHA = "bd27271115df105a3d8b4941001cb81de73188716988ed62815764906c9ebdcf"
METRICS_SHA = "bf89c71789c258ea1b55f9c3e3950d048ca36608137674ad875fb3c0880d2f79"
ARCHIVE = HERE / "逐图预测.zip"
EVIDENCE = HERE / "评测证据.json"
BATCH = 4
MEAN, STD = (.485, .456, .406), (.229, .224, .225)

ADE_NAMES = {
    90: "airplane", 127: "bicycle", 76: "boat", 103: "ship", 98: "bottle", 80: "bus",
    20: "car", 102: "van", 19: "chair", 30: "armchair", 75: "swivel chair", 15: "table",
    116: "minibike", 12: "person", 17: "plant", 125: "pot", 23: "sofa",
    89: "television receiver", 141: "crt screen", 143: "monitor",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_validation(root, validation):
    ids_path = validation / "ids.txt"
    split_path = validation / "split_validation.json"
    ids = ids_path.read_text(encoding="utf-8-sig").split()
    split = read_json(split_path)
    if len(ids) != 315 or len(set(ids)) != 315 or ids != split["validation"]:
        raise ValueError("The fixed 315-image order does not match the IK29 validation manifest")
    dataset = root / "VOCdataset"
    classification = load_classification(dataset)
    truth = []
    for image_id in ids:
        raw = validation / "ground_truth_npz" / f"{image_id}.npz"
        with np.load(raw, allow_pickle=False) as archive:
            labels, mask = archive["class_labels"], archive["mask"]
        if labels.shape != (20,) or not np.array_equal(labels, classification[image_id]):
            raise ValueError(f"{image_id}: course classification labels differ from the frozen truth")
        mask_path = dataset / "trainval" / "trainval_segmentations" / f"{image_id}.png"
        with Image.open(mask_path) as pic:
            if not np.array_equal(mask, np.asarray(pic)):
                raise ValueError(f"{image_id}: course mask differs from the frozen truth")
        image_path = dataset / "trainval" / "trainval_images" / f"{image_id}.jpg"
        with Image.open(image_path) as pic:
            if (pic.height, pic.width) != mask.shape:
                raise ValueError(f"{image_id}: input image and label geometry mismatch")
        truth.append((image_path, labels, mask))
    return ids, truth, {
        "images": len(ids), "ordered_ids_sha256": digest(ids_path), "split_json_sha256": digest(split_path),
        "ik29_validation_hash": split["sha256"],
    }


def load_models(meta_path, seg_dir):
    import timm
    import transformers
    from timm.models.convnext import checkpoint_filter_fn
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    meta_sha, seg_sha = digest(meta_path), digest(seg_dir / "pytorch_model.bin")
    if meta_sha != META_SHA or seg_sha != SEG_SHA:
        raise ValueError("An input checkpoint hash differs from the downloaded official weights")
    cfg = read_json(seg_dir / "config.json")
    ade_names = {int(k): v.strip() for k, v in cfg["id2label"].items()}
    if len(ade_names) != 150 or any(ade_names.get(k) != name for k, name in ADE_NAMES.items()):
        raise ValueError("NVIDIA label names do not match the fixed projection")
    native = torch.load(meta_path, map_location="cpu", weights_only=True)["model"]
    if native["head.weight"].shape != (1000, 1536) or native["head.bias"].shape != (1000,):
        raise ValueError("The original Meta ImageNet-1K head is required")
    conv = timm.create_model("convnextv2_large.fcmae_ft_in22k_in1k_384", pretrained=False)
    conv.load_state_dict(checkpoint_filter_fn(native, conv), strict=True)
    del native
    config = conv.pretrained_cfg
    if tuple(config["input_size"]) != (3, 384, 384) or config["interpolation"] != "bicubic" or config["crop_mode"] != "squash":
        raise ValueError("Unexpected timm preprocessing for the Meta weight")
    label_dir = Path(timm.__file__).parent / "data" / "_info"
    ids_file = label_dir / "imagenet_synsets.txt"
    synsets = ids_file.read_text(encoding="utf-8").split()
    labels = dict(line.split("\t", 1) for line in (label_dir / "imagenet_synset_to_lemma.txt").read_text(
        encoding="utf-8").splitlines() if "\t" in line)
    if len(synsets) != len(set(synsets)) or len(synsets) != 1000:
        raise ValueError("Expected the model's canonical ImageNet-1K label order")
    seg, state = SegformerForSemanticSegmentation.from_pretrained(
        seg_dir, local_files_only=True, use_safetensors=False, output_loading_info=True
    )
    if seg.config.num_labels != 150 or seg.decode_head.classifier.out_channels != 150 or any(
        state.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Official ADE20K head failed strict loading checks: {state}")
    processor = SegformerImageProcessor.from_pretrained(seg_dir, local_files_only=True)
    if (processor.size != {"height": 512, "width": 512} or int(processor.resample) != 2 or
            tuple(processor.image_mean) != MEAN or tuple(processor.image_std) != STD):
        raise ValueError("Unexpected official SegFormer preprocessing")
    mapping = [
        {"voc_label": name, "voc_segmentation_id": k + 1,
         "imagenet": [{"index": n, "synset": synsets[n], "label": labels[synsets[n]]} for n in cls],
         "ade": [{"index": n, "label": ade_names[n]} for n in pix]}
        for k, (name, cls, pix) in enumerate(zip(VOC, IMAGE_GROUPS, SEG_GROUPS, strict=True))
    ]
    save_json(HERE / "类别映射.json", mapping)
    metadata = {
        "torch": torch.__version__, "timm": timm.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0), "precision": "FP32", "tf32": False, "batch": BATCH,
        "classification": {"source": META_URL, "weight_sha256": meta_sha,
                           "label_order_sha256": digest(ids_file), "strict_keys": True, "head": 1000},
        "segmentation": {"repo": SEG_REPO, "revision": SEG_REVISION, "weight_sha256": seg_sha,
                         "config_sha256": digest(seg_dir / "config.json"), "published_digest_matches": True,
                         "preprocessing_sha256": digest(seg_dir / "preprocessor_config.json"),
                         "strict_keys": True, "head": 150},
    }
    return conv.float().cuda().eval(), seg.float().cuda().eval(), processor, metadata


def pil_array(array):
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return output.getvalue()


@torch.inference_mode()
def predict(ids, truth, conv, seg, processor):
    partial = ARCHIVE.with_suffix(".zip.partial")
    mean = torch.tensor(MEAN)[None, :, None, None].cuda()
    std = torch.tensor(STD)[None, :, None, None].cuda()
    start = time.monotonic()
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("ids.txt", "\n".join(ids) + "\n")
        for begin in range(0, len(ids), BATCH):
            batch_ids = ids[begin:begin + BATCH]
            batch_truth = truth[begin:begin + BATCH]
            images = []
            for path, _, _ in batch_truth:
                with Image.open(path) as raw:
                    images.append(raw.convert("RGB"))
            pixels = np.stack([np.asarray(img.resize((384, 384), Image.Resampling.BICUBIC)) for img in images])
            cls_pixels = torch.from_numpy(pixels).permute(0, 3, 1, 2).cuda().float() / 255.
            raw_cls = conv((cls_pixels - mean) / std).float()
            if raw_cls.shape != (len(batch_ids), 1000) or not torch.isfinite(raw_cls).all():
                raise ValueError("The official classification head returned unexpected logits")
            official_prob = raw_cls.softmax(-1).cpu()
            projected = project_imagenet(official_prob)
            seg_pixels = processor(images=images, return_tensors="pt")["pixel_values"].cuda().float()
            if tuple(seg_pixels.shape) != (len(images), 3, 512, 512):
                raise ValueError("Unexpected SegFormer batch shape")
            raw_seg = seg(pixel_values=seg_pixels).logits
            if raw_seg.ndim != 4 or raw_seg.shape[:2] != (len(images), 150) or not torch.isfinite(raw_seg).all():
                raise ValueError("The official segmentation head returned unexpected logits")
            for i, image_id in enumerate(batch_ids):
                values = io.BytesIO()
                np.savez(values, imagenet_probabilities=official_prob[i].numpy(),
                         voc_probabilities=projected[i].numpy(), voc_present=(projected[i] >= .50).numpy())
                archive.writestr(f"class/{image_id}.npz", values.getvalue())
                size = batch_truth[i][2].shape
                ade, voc = restore_segmentation(raw_seg[i], size)
                archive.writestr(f"seg/ade/{image_id}.png", pil_array(ade.cpu().numpy()))
                archive.writestr(f"seg/voc/{image_id}.png", pil_array(voc.cpu().numpy()))
            if (begin % 40) == 0:
                print(f"{begin + len(batch_ids)}/{len(ids)} images, {time.monotonic()-start:.1f} s", flush=True)
    partial.replace(ARCHIVE)


def read_png(archive, name):
    with Image.open(io.BytesIO(archive.read(name))) as picture:
        return np.array(picture)


def score_saved(ids, truth):
    projected, masks, ade_counts = [], [], np.zeros(150, dtype=np.int64)
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None or archive.read("ids.txt").decode("utf-8").split() != ids:
            raise ValueError("Prediction archive integrity or image order mismatch")
        if len(archive.namelist()) != len(ids) * 3 + 1:
            raise ValueError("Prediction archive contains a missing or unexpected entry")
        for image_id, (_, _, actual_mask) in zip(ids, truth, strict=True):
            with np.load(io.BytesIO(archive.read(f"class/{image_id}.npz")), allow_pickle=False) as rec:
                official = rec["imagenet_probabilities"]
                mapped = rec["voc_probabilities"]
                present = rec["voc_present"]
            if (official.shape != (1000,) or not np.isfinite(official).all()
                    or (official < 0).any() or abs(float(official.sum()) - 1.) > 1e-5):
                raise ValueError(f"{image_id}: invalid ImageNet softmax record")
            reconstructed = project_imagenet(torch.from_numpy(official)[None])[0].numpy()
            if not np.array_equal(reconstructed, mapped) or not np.array_equal(mapped >= .50, present):
                raise ValueError(f"{image_id}: classification mapping does not replicate")
            ade = read_png(archive, f"seg/ade/{image_id}.png")
            voc = read_png(archive, f"seg/voc/{image_id}.png")
            if ade.shape != actual_mask.shape or not np.array_equal(map_ade_mask(ade), voc):
                raise ValueError(f"{image_id}: original-size mask projection mismatch")
            projected.append(mapped)
            masks.append(voc)
            ade_counts += np.bincount(ade[actual_mask != 255], minlength=150)
    probabilities = np.stack(projected)
    labels = np.stack([r[1] for r in truth])
    predictions = probabilities >= .50
    tp = np.count_nonzero(predictions & (labels == 1), axis=0)
    fp = np.count_nonzero(predictions & (labels == -1), axis=0)
    fn = np.count_nonzero(~predictions & (labels == 1), axis=0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    full_f1 = macro_f1(probabilities, labels, threshold=.50)
    if not np.isclose(full_f1, f1.mean(), rtol=0, atol=1e-12):
        raise ValueError("Classification diagnostic counts disagree with the course scorer")
    cls_supported = np.array([bool(group) for group in IMAGE_GROUPS])

    gt_masks = [row[2] for row in truth]
    conf = confusion_matrix(masks, gt_masks, num_classes=21, ignore=255)
    seg_gt, seg_pred, diag = conf.sum(1), conf.sum(0), conf.diagonal()
    union = seg_gt + seg_pred - diag
    iou = np.divide(diag, union, out=np.zeros(21, dtype=np.float64), where=union > 0)
    full_miou, _ = mean_iou(masks, gt_masks, num_classes=21, ignore=255)
    if not np.isclose(full_miou, iou[union > 0].mean(), rtol=0, atol=1e-12):
        raise ValueError("Segmentation diagnostic counts disagree with the course scorer")
    seg_supported = np.array([False, *map(bool, SEG_GROUPS)])
    missing_pixels = int(seg_gt[1:][~seg_supported[1:]].sum())
    return {
        "classification": {
            "macro_f1": full_f1, "covered_macro_f1": float(f1[cls_supported].mean()),
            "covered_classes": int(cls_supported.sum()),
            "images_with_voc_prediction": int(np.count_nonzero(predictions.any(1))),
            "images_with_multiple_voc_predictions": int(np.count_nonzero(predictions.sum(1) > 1)),
            "unsupported_classes": [name for name, supported in zip(VOC, cls_supported, strict=True) if not supported],
            "per_class": [
                {"class": name, "covered": bool(cls_supported[i]), "f1": float(f1[i]), "tp": int(tp[i]),
                 "fp": int(fp[i]), "fn": int(fn[i]), "difficult": int(np.count_nonzero(labels[:, i] == 0))}
                for i, name in enumerate(VOC)
            ],
        },
        "segmentation": {
            "miou": full_miou, "covered_foreground_miou": float(iou[seg_supported].mean()),
            "covered_foreground_classes": int(seg_supported.sum()),
            "source_ade_classes_used": int(np.count_nonzero(ade_counts)),
            "unsupported_classes": [name for name, supported in zip(VOC, seg_supported[1:], strict=True) if not supported],
            "uncovered_gt_foreground_pixels": missing_pixels,
            "gt_foreground_pixels": int(seg_gt[1:].sum()),
            "active_course_classes": int(np.count_nonzero(union)),
            "per_class": [
                {"class": name, "covered": "background_projection" if i == 0 else bool(seg_supported[i]),
                 "iou": float(iou[i]), "true_pixels": int(seg_gt[i]), "predicted_pixels": int(seg_pred[i]),
                 "correct_pixels": int(diag[i]), "union_pixels": int(union[i])}
                for i, name in enumerate(("background", *VOC))
            ],
        },
    }


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.partial")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        table = csv.DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    temporary.replace(path)


def write_tables(results, count):
    cls = results["classification"]
    seg = results["segmentation"]
    write_csv(HERE / "单任务分数.csv", [
        {"模型": "ConvNeXt V2-Large 官方 ImageNet-1K 头", "任务": "多标签分类投影", "图像数": count,
         "指标": "Macro-F1", "主分_%": f"{cls['macro_f1']*100:.6f}", "课程计分类别": 20,
         "有映射前景类": cls["covered_classes"], "覆盖类均值_%": f"{cls['covered_macro_f1']*100:.6f}"},
        {"模型": "SegFormer-B4 官方 ADE20K 头", "任务": "语义分割投影", "图像数": count,
         "指标": "mIoU", "主分_%": f"{seg['miou']*100:.6f}", "课程计分类别": 21,
         "有映射前景类": seg["covered_foreground_classes"],
         "覆盖类均值_%": f"{seg['covered_foreground_miou']*100:.6f}"},
    ])
    per_class = []
    for mode, metric in (("classification", "f1"), ("segmentation", "iou")):
        for row in results[mode]["per_class"]:
            per_class.append({"任务": mode, "类别": row["class"], "映射": row["covered"], "指标": metric,
                              "分数_%": f"{row[metric]*100:.6f}", **{
                                  k: row.get(k, "") for k in ("tp", "fp", "fn", "difficult", "true_pixels",
                                                              "predicted_pixels", "correct_pixels", "union_pixels")
                              }})
    write_csv(HERE / "逐类分数.csv", per_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--meta-weight", type=Path, default=WORKSPACE / "tmp" / "teacher_voc_official_fb" / META_NAME)
    parser.add_argument("--segformer-dir", type=Path, default=WORKSPACE / "tmp" / "teacher_voc_official_hf")
    parser.add_argument("--verify", action="store_true", help="Recompute both scores from saved predictions")
    args = parser.parse_args()
    torch.set_num_threads(2)
    validation = args.validation_dir or args.course_root / "INIT-KD_ep29_native"
    if digest(COURSE / "metrics.py") != METRICS_SHA:
        raise ValueError("Course score implementation differs from the verified file")
    ids, truth, data = load_validation(args.course_root, validation)
    if args.verify:
        evidence = read_json(EVIDENCE)
        if evidence["validation"] != data or evidence["prediction_sha256"] != digest(ARCHIVE):
            raise ValueError("Evaluation input or prediction archive changed")
        recomputed = score_saved(ids, truth)
        if recomputed != evidence["scores"]:
            raise RuntimeError("Independent score replay differs from saved evaluation")
        save_json(HERE / "复评.json", {"images": len(ids), "confirmed": True,
                                       "prediction_sha256": evidence["prediction_sha256"],
                                       "macro_f1": recomputed["classification"]["macro_f1"],
                                       "miou": recomputed["segmentation"]["miou"]})
        print("Independent archive rescore verified both metrics on", len(ids), "images.", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run from the CUDA-capable local environment")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    conv, seg, processor, models = load_models(args.meta_weight, args.segformer_dir)
    print("Both official output heads strictly loaded. Starting fixed-map inference.", flush=True)
    predict(ids, truth, conv, seg, processor)
    result = score_saved(ids, truth)
    write_tables(result, len(ids))
    save_json(EVIDENCE, {"validation": data, "models": models, "scores": result, "metrics_sha256": METRICS_SHA,
                         "prediction_sha256": digest(ARCHIVE), "mapping_sha256": digest(HERE / "类别映射.json")})
    print("Official teacher Macro-F1 and mIoU", result["classification"]["macro_f1"],
          result["segmentation"]["miou"], flush=True)


if __name__ == "__main__":
    main()
