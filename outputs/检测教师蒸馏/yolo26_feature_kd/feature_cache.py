"""Cache official YOLO26l P3/P4 vectors at matched native VOC FCOS sites."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import grid_sample

from voc_heads import assignment
from voc_heads.geometry import ImageGeometry


TEACHER_SIZE = 832
STUDENT_SIZE = 512
CHANNELS = (256, 512)
VIEWS = ("original", "flip")
STRIDES = assignment.STRIDES[:2]
STUDENT_SHAPES = tuple((STUDENT_SIZE // stride,) * 2 for stride in assignment.STRIDES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aligned_grid(points, student, teacher, stride):
    """Map canvas edge coordinates through the original image, then to grid_sample."""
    require(student.original_size == teacher.original_size, "Geometry is for different source sizes")
    student_left, student_top = student.pad_xy
    student_h, student_w = student.resized_size
    teacher_left, teacher_top = teacher.pad_xy
    teacher_h, teacher_w = teacher.resized_size
    teacher_canvas_h, teacher_canvas_w = teacher.canvas_size
    p = points.float()
    u = (p[:, 0] - student_left) / student_w
    v = (p[:, 1] - student_top) / student_h
    inside_student = (0 <= u) & (u < 1) & (0 <= v) & (v < 1)
    if student.flipped != teacher.flipped:
        u = 1 - u
    x = u * teacher_w + teacher_left
    y = v * teacher_h + teacher_top

    # Keep only positions whose bilinear support consists of valid teacher cells.
    limits_x = torch.arange(teacher_canvas_w // stride, device=p.device) * stride + stride / 2
    limits_y = torch.arange(teacher_canvas_h // stride, device=p.device) * stride + stride / 2
    content_x = limits_x[(teacher_left <= limits_x) & (limits_x < teacher_left + teacher_w)]
    content_y = limits_y[(teacher_top <= limits_y) & (limits_y < teacher_top + teacher_h)]
    keep = torch.zeros_like(inside_student)
    if content_x.numel() and content_y.numel():
        keep = (inside_student & (x >= content_x[0]) & (x <= content_x[-1])
                & (y >= content_y[0]) & (y <= content_y[-1]))
    grid = torch.stack((2 * x / teacher_canvas_w - 1, 2 * y / teacher_canvas_h - 1), dim=-1)
    return grid, keep


def sample_teacher(feature, grid):
    """Read only the selected C-vectors in FP32 before serialization."""
    if not len(grid):
        return torch.empty((0, feature.shape[0]), dtype=torch.float32, device=feature.device)
    return grid_sample(feature[None].float(), grid.to(feature.device).float()[None, :, None],
                       mode="bilinear", align_corners=False)[0, :, :, 0].T


def native_points(student, voc_boxes, labels, matched_gt):
    """Use the student's native assignment on the entire XML in its original row order."""
    points, strides = assignment.make_points(STUDENT_SHAPES, voc_boxes.device)
    boxes = student.voc_boxes_to_canvas(voc_boxes)
    indices, _ = assignment.assign_points(points, strides, assignment.valid_points(points, student), boxes, labels)
    permitted = torch.tensor(list(matched_gt), dtype=indices.dtype, device=indices.device)
    levels, start = {}, 0
    for level, (height, width) in enumerate(STUDENT_SHAPES[:2]):
        section = slice(start, start + height * width)
        gt_indices = indices[section]
        keep = torch.nonzero(torch.isin(gt_indices, permitted), as_tuple=True)[0]
        levels[level] = keep, gt_indices[keep], points[section][keep]
        start = section.stop
    return levels


def save_shard(cache_dir, iid, views, metadata):
    destination = Path(cache_dir) / f"{iid}.npz"
    partial = destination.with_suffix(".partial")
    arrays = {"metadata": np.array(json.dumps(metadata, allow_nan=False, sort_keys=True))}
    for name, levels in zip(VIEWS, views, strict=True):
        for level, (flat, gt, vec) in levels.items():
            arrays.update({f"{name}_{level}_flat": flat, f"{name}_{level}_gt": gt, f"{name}_{level}_vec": vec})
    with partial.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(partial, destination)


def _read_view(shard, name):
    result = {}
    for level in range(2):
        flat, gt, vec = (shard[f"{name}_{level}_{key}"] for key in ("flat", "gt", "vec"))
        require(flat.ndim == gt.ndim == 1 and vec.shape == (len(flat), CHANNELS[level])
                and len(gt) == len(flat) and flat.dtype == gt.dtype == np.int32 and vec.dtype == np.float16,
                f"Invalid feature shard arrays at {name} P{level + 3}")
        result[level] = flat, gt, vec
    return result


def load_points(cache_dir, iid, flipped):
    with np.load(Path(cache_dir) / f"{iid}.npz", allow_pickle=False) as shard:
        return _read_view(shard, VIEWS[int(flipped)])


def _predictor_class(capture):
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect import DetectionPredictor

    class TracedLetterBox(LetterBox):
        @staticmethod
        def _update_labels(labels, ratio, left, top):
            h, w = labels["img"].shape[:2]
            labels["raster"] = ((round(h * ratio[1]), round(w * ratio[0])), (left, top))
            return labels

    class FeaturePredictor(DetectionPredictor):
        def pre_transform(self, images):
            require(not self.args.rect and tuple(self.imgsz) == (TEACHER_SIZE, TEACHER_SIZE),
                    "Teacher preprocessing must be fixed square 832 letterboxing")
            letterbox = TracedLetterBox(self.imgsz, auto=False, stride=self.model.stride)
            framed = [letterbox(labels={"img": image}) for image in images]
            self.rasters = [item["raster"] for item in framed]
            return [item["img"] for item in framed]

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            features = capture.pop("latest", None)
            require(features is not None and not self.model.end2end and img.dtype == torch.float32,
                    "Expected FP32 one-to-many YOLO Detect inputs")
            for feature, stride, channels in zip(features, STRIDES, CHANNELS, strict=True):
                side = TEACHER_SIZE // stride
                require(feature.dtype == torch.float32 and tuple(feature.shape) == (len(img), channels, side, side),
                        f"Unexpected pre-Detect feature shape at stride {stride}: {tuple(feature.shape)}")
            results = super().postprocess(preds, img, orig_imgs, **kwargs)
            for i, (result, raster) in enumerate(zip(results, self.rasters, strict=True)):
                result.feature_maps = tuple(feature[i] for feature in features)
                result.feature_raster = raster
            return results

    return FeaturePredictor


def _matched_view(result, src, gt, flipped, class_map, matcher, subset_flags):
    require(tuple(result.orig_shape) == src and Path(result.path).stem == gt["image_id"],
            "Teacher result order or image geometry differed")
    detector = result.boxes.cpu()
    labels = detector.cls.long().tolist()
    scores = detector.conf.tolist()
    indices = [i for i, label in enumerate(labels) if label in class_map and scores[i] >= .50]
    boxes = detector.xyxy.numpy()[indices].copy()
    if flipped:
        boxes[:, [0, 2]] = src[1] - boxes[:, [2, 0]]
    predictions = {"boxes": boxes, "labels": [class_map[labels[i]] for i in indices],
                   "scores": [scores[i] for i in indices]}
    matches = matcher(predictions, gt)
    voc_boxes = torch.as_tensor(gt["boxes"], dtype=torch.float32).reshape(-1, 4)
    voc_boxes[:, :2] += 1
    voc_labels = torch.as_tensor(gt["labels"], dtype=torch.long)
    student = ImageGeometry.letterbox(src, (STUDENT_SIZE,) * 2, flipped=flipped)
    resized, pad = result.feature_raster
    teacher = ImageGeometry(src, resized, (TEACHER_SIZE,) * 2, pad, flipped=flipped)
    assigned = native_points(student, voc_boxes, voc_labels, matches)
    result_vectors = {}
    active = set()
    for level, (flat, gt_indices, points) in assigned.items():
        feature = result.feature_maps[level]
        grid, keep = aligned_grid(points, student, teacher, STRIDES[level])
        vectors = sample_teacher(feature, grid[keep]).half().cpu().numpy()
        require(np.isfinite(vectors).all(), f"Non-finite teacher feature on {gt['image_id']}")
        selected_gt = gt_indices[keep].numpy().astype(np.int32)
        result_vectors[level] = flat[keep].numpy().astype(np.int32), selected_gt, vectors
        active.update(selected_gt.tolist())
    tiny, crowded = subset_flags(gt["boxes"], src)
    coverage = {}
    for label, flags in (("all", np.ones(len(tiny), bool)), ("ordinary", ~(tiny | crowded)),
                         ("tiny", tiny), ("crowded", crowded)):
        coverage[label] = [int(flags.sum()), sum(int(flags[i]) for i in matches),
                           sum(int(flags[i]) for i in active)]
    metadata = dict(coverage=coverage, original_size=src, student_resized=student.resized_size,
                    student_padding=student.pad_xy, teacher_resized=teacher.resized_size,
                    teacher_padding=teacher.pad_xy)
    return result_vectors, metadata


def _write_json(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _read_shard(path, iid, totals):
    with np.load(path, allow_pickle=False) as shard:
        info = json.loads(shard["metadata"].item())
        require(info["image_id"] == iid, f"Feature cache ID differs on {path.name}")
        for name in VIEWS:
            view = _read_view(shard, name)
            summary = totals[name]
            for level, arrays in view.items():
                flat, gt, vec = arrays
                require((flat >= 0).all() and (flat < np.prod(STUDENT_SHAPES[level])).all()
                        and np.all(flat[1:] > flat[:-1]) and (gt >= 0).all() and np.isfinite(vec).all(),
                        f"Invalid cached point index or value on {iid}/{name}/P{level + 3}")
                summary["points"][level] += len(flat)
            summary["empty_images"] += int(not any(len(level[0]) for level in view.values()))
            for key, counts in info[name]["coverage"].items():
                summary[key] = [before + value for before, value in zip(summary[key], counts, strict=True)]


@torch.inference_mode()
def run(args):
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.utils.patches import imread

    here = Path(__file__).resolve().parent
    sys.path.extend(str(p) for p in (Path(os.environ.get("VOC_PILOT", here.parent)),
                                     Path(os.environ.get("YOLO_TEACHER_CODE", here.parent / "yolo26_teacher"))))
    import eval_yolo as course
    import eval_yolo_official as official
    from compare_val315 import SPLIT_SHA
    from evidence import match_instances

    def check_time():
        if time.time() >= args.deadline_unix:
            raise TimeoutError("Teacher feature extraction reached its deadline")

    started = time.monotonic()
    require(ultralytics.__version__ == "8.4.30", "Expected Ultralytics 8.4.30")
    require(course.sha(args.weights) == official.OFFICIAL_SHA, "Expected the archived official YOLO26l weights")
    require(course.sha(args.split) == SPLIT_SHA, "Wrong authenticated training split")
    split = json.loads(args.split.read_bytes())
    train, val = split["train"], split["validation"]
    require(len(train) == len(set(train)) == 1258 and len(val) == len(set(val)) == 315 and not set(train).intersection(val)
            and course.id_hash(train) == course.TRAIN_SHA and course.id_hash(val) == course.VAL_SHA,
            "Training IDs or order differ from the course split")
    require(args.batch >= 1 and (args.limit is None or 1 <= args.limit <= len(train)), "Invalid batch or pilot size")
    ids = train[:args.limit]
    paths, annotations = course.image_paths(args.data_root, ids)
    require(annotations is not None, "Feature extraction requires the original course XML files")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source = dict(data_root=str(args.data_root.resolve()), split_sha256=SPLIT_SHA, train_ids_sha256=course.TRAIN_SHA,
                  teacher_sha256=official.OFFICIAL_SHA, code_sha256=course.sha(Path(__file__)),
                  assigner_sha256=course.sha(Path(assignment.__file__)), ultralytics=ultralytics.__version__,
                  torch=str(torch.__version__), teacher_protocol=course.CONFIG, teacher_channels=list(CHANNELS),
                  geometry_sha256=course.sha(Path(sys.modules[ImageGeometry.__module__].__file__)),
                  xml_reader_sha256=course.sha(Path(course.__file__)),
                  matcher_sha256=course.sha(Path(sys.modules[match_instances.__module__].__file__)))
    source_file = out / "cache_source.json"
    if source_file.exists():
        require(json.loads(source_file.read_text(encoding="utf-8")) == source, "Cannot reuse teacher cache with changed provenance")
    else:
        _write_json(source_file, source)

    missing = [(iid, path) for iid, path in zip(ids, paths, strict=True) if not (out / f"{iid}.npz").exists()]
    if missing:
        check_time()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = YOLO(str(args.weights), task="detect")
        model.model.eval().requires_grad_(False)
        detect = model.model.model[-1]
        require(tuple(int(s) for s in detect.stride) == assignment.STRIDES[:3], "Wrong YOLO neck strides")
        class_map = {c: i + 1 for i, c in enumerate(official.class_map(model.names))}
        capture = {}

        def hook(_module, inputs):
            capture["latest"] = tuple(inputs[0][:2])

        with detect.register_forward_pre_hook(hook):
            predictor = _predictor_class(capture)
            for start in range(0, len(missing), args.batch):
                check_time()
                group = missing[start:start + args.batch]
                images = [imread(str(path)) for _, path in group]
                require(all(image is not None for image in images), "Could not decode a training image")
                targets = [dict(course.image_gt(path, annotations, image.shape[:2]), image_id=iid)
                           for (iid, path), image in zip(group, images, strict=True)]
                views, metadata = [], [{"image_id": iid} for iid, _ in group]
                for name in VIEWS:
                    check_time()
                    flipped = name == "flip"
                    frames = [Image.fromarray(image[:, ::-1 if flipped else 1, ::-1]) for image in images]
                    for frame, (_, path) in zip(frames, group, strict=True):
                        frame.filename = str(path)
                    predictions = model.predict(source=frames, predictor=predictor, device=args.device,
                                                batch=args.batch, save=False, verbose=False, **course.CONFIG)
                    layer_rows = []
                    for i, (pred, image, target) in enumerate(zip(predictions, images, targets, strict=True)):
                        row, metadata[i][name] = _matched_view(pred, image.shape[:2], target, flipped,
                                                               class_map, match_instances, course.subset_flags)
                        layer_rows.append(row)
                    views.append(layer_rows)
                    del predictions, pred
                for (iid, _), geometry, layers in zip(group, metadata, zip(*views, strict=True), strict=True):
                    save_shard(out, iid, layers, geometry)
                if start % (10 * args.batch) == 0:
                    print("FEATURE_CACHE_PROGRESS", min(start + args.batch, len(missing)), len(missing), flush=True)
        del model, detect

    totals = {name: dict(all=[0] * 3, ordinary=[0] * 3, tiny=[0] * 3, crowded=[0] * 3,
                         points=[0, 0], empty_images=0) for name in VIEWS}
    hashes = {}
    for iid in ids:
        check_time()
        path = out / f"{iid}.npz"
        _read_shard(path, iid, totals)
        hashes[iid] = course.sha(path)
    if args.limit is None:
        require(all(totals[name]["all"][0] == 2620 and totals[name]["tiny"][0] == 237
                    and totals[name]["crowded"][0] == 634 for name in VIEWS), "Course XML GT totals differ")
    manifest = dict(images=len(ids), views=2 * len(ids), ids=ids, channels=list(CHANNELS), coverage=totals,
                    coverage_fields=["GT", "matched_teacher", "has_feature_support"], provenance=source,
                    shard_sha256=hashes, new_images=len(missing), elapsed_seconds=time.monotonic() - started,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0)
    _write_json(out / "cache_manifest.json", manifest)
    print("FEATURE_CACHE_COMPLETE", manifest["images"], manifest["views"], totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-root", "split", "weights", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
