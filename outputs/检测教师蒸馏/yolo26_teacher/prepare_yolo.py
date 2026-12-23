"""Prepare course VOC boxes and archived image lists for YOLO26 teacher training."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
from xml.etree import ElementTree as ET

from PIL import Image


NAMES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
         "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
         "pottedplant", "sheep", "sofa", "train", "tvmonitor")
SPLITS = {
    "teacher_train": (1058, "cf20dd54a856a4d72e28a6fdbcc4ec0e1696e0635e0ad50be768ba204a7d6c20"),
    "teacher_dev": (200, "c273580005a4bffa3da56da89406546878da514cfeae8452a311d83315940957"),
    "train": (1258, "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"),
    "validation": (315, "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"),
}
YAMLS = {"pilot": ("teacher_train", "teacher_dev"), "full": ("train", "teacher_dev"),
         "final": ("train", "validation")}


def digest(content):
    return hashlib.sha256(content).hexdigest()


def lines(values):
    return "".join(f"{value}\n" for value in values).encode("utf-8")


def atomic_write(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checked_splits(root, split_path):
    frozen = json.loads(split_path.read_bytes())
    ids = {key: frozen[key] for key in SPLITS}
    for key, (count, expected) in SPLITS.items():
        if len(set(ids[key])) != count or len(ids[key]) != count or digest(lines(ids[key])) != expected:
            raise ValueError(f"{key} does not match the archived count and ordered IDs.")
    master = sorted((root / "split_trainval.txt").read_text(encoding="utf-8-sig").split())
    random.Random(42).shuffle(master)
    if (frozen["seed"] != 42 or len(set(master)) != 1573 or master != ids["train"] + ids["validation"]
            or set(ids["teacher_train"]) & set(ids["teacher_dev"])
            or set(ids["teacher_train"] + ids["teacher_dev"]) != set(ids["train"])):
        raise ValueError("VOC image inventory or training/development/validation partition mismatch.")
    return ids


def image_link(src, dst, source_sha):
    if dst.exists():
        if dst.samefile(src) or digest(dst.read_bytes()) == source_sha:
            return
        raise ValueError(f"Existing output JPEG differs from VOC input: {dst}")
    try:
        os.link(src, dst)
    except FileExistsError:
        if digest(dst.read_bytes()) != source_sha:
            raise
    except OSError:
        # A mounted data volume can be a different filesystem from the training runs.
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copyfile(src, temporary)
            if digest(temporary.read_bytes()) != source_sha:
                raise ValueError(f"Incomplete JPEG copy: {src}")
            os.replace(temporary, dst)
        finally:
            temporary.unlink(missing_ok=True)


def label_bytes(xml, width, height, image_id):
    annotation = ET.fromstring(xml)
    if (int(annotation.findtext("size/width")), int(annotation.findtext("size/height"))) != (width, height):
        raise ValueError(f"XML and JPEG dimensions differ: {image_id}")
    text, labels = [], []
    maximum_error = 0.
    for obj in annotation.findall("object"):
        label = NAMES.index(obj.findtext("name"))
        xmin, ymin, right, bottom = (int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        left, top = xmin - 1, ymin - 1
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid VOC box in {image_id}: {(xmin, ymin, right, bottom)}")
        xywh = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                (right - left) / width, (bottom - top) / height)
        row = f"{label} " + " ".join(f"{v:.12f}" for v in xywh)
        cx, cy, w, h = map(float, row.split()[1:])
        decoded = ((cx - w / 2) * width, (cy - h / 2) * height,
                   (cx + w / 2) * width, (cy + h / 2) * height)
        maximum_error = max(maximum_error, *(abs(a-b) for a, b in zip(decoded, (left, top, right, bottom))))
        text.append(row)
        labels.append(label)
    if len(set(text)) != len(text) or maximum_error >= 1e-5:
        raise ValueError(f"YOLO conversion loses one or more original boxes in {image_id}")
    return lines(text), labels, maximum_error


def prepare(dataset, split, output):
    dataset, split, output = (Path(p).resolve() for p in (dataset, split, output))
    ids = checked_splits(dataset, split)
    memberships = {k: set(v) for k, v in ids.items()}
    for group in SPLITS:
        for folder in ("images", "labels"):
            (output / folder / group).mkdir(parents=True, exist_ok=True)
    (output / "lists").mkdir(exist_ok=True)
    counts = {k: Counter() for k in ids}
    empty = Counter()
    archives = {key: hashlib.sha256() for key in ("jpeg", "xml", "yolo_labels")}
    maximum_error = 0.
    for iid in sorted(ids["train"] + ids["validation"]):
        src = dataset / "trainval/trainval_images" / f"{iid}.jpg"
        jpeg = src.read_bytes()
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.format != "JPEG" or jpeg[-2:] != b"\xff\xd9" or image.getexif().get(274, 1) != 1:
                raise ValueError(f"Unexpected JPEG encoding or orientation in {src}")
            width, height = image.size
        xml = (dataset / "trainval/trainval_annotations" / f"{iid}.xml").read_bytes()
        labels, classes, error = label_bytes(xml, width, height, iid)
        maximum_error = max(maximum_error, error)
        image_sha = digest(jpeg)
        for key, checksum in (("jpeg", image_sha), ("xml", digest(xml)), ("yolo_labels", digest(labels))):
            archives[key].update(f"{iid} {checksum}\n".encode())
        for group, members in memberships.items():
            if iid in members:
                image_link(src, output / "images" / group / f"{iid}.jpg", image_sha)
                atomic_write(output / "labels" / group / f"{iid}.txt", labels)
                counts[group].update(classes)
                empty[group] += int(not classes)

    summary = {}
    for key, group_ids in ids.items():
        paths = [(output / "images" / key / f"{i}.jpg").as_posix() for i in group_ids]
        data = lines(paths)
        atomic_write(output / "lists" / f"{key}.txt", data)
        summary[key] = dict(images=len(paths), instances=sum(counts[key].values()), empty_images=empty[key],
                            instances_by_class={c: counts[key][i] for i, c in enumerate(NAMES)},
                            ids_sha256=SPLITS[key][1], list_file_sha256=digest(data))
    configs = {}
    for name, (fit, val) in YAMLS.items():
        # JSON string quoting is valid YAML and handles Unicode, spaces and Windows drives.
        yaml = (f"path: {json.dumps(output.as_posix(), ensure_ascii=False)}\ntrain: lists/{fit}.txt\n"
                f"val: lists/{val}.txt\nnc: {len(NAMES)}\nnames: {json.dumps(NAMES)}\n").encode("utf-8")
        atomic_write(output / f"{name}.yaml", yaml)
        configs[name] = dict(train=fit, val=val, overlap=len(memberships[fit] & memberships[val]),
                             sha256=digest(yaml))
    manifest = dict(dataset=str(dataset), split_sha256=digest(split.read_bytes()),
                    master_ids_sha256=digest((dataset / "split_trainval.txt").read_bytes()),
                    names=list(NAMES), course_class_id_offset=1,
                    xml_edges="0-based continuous xyxy = [xmin-1,ymin-1,xmax,ymax]",
                    label_columns=["class_id_0based", "normalized_cx", "normalized_cy", "normalized_w", "normalized_h"],
                    max_label_roundtrip_error_px=maximum_error, splits=summary, configs=configs,
                    full_validation_usage="The 200 teacher_dev images are part of the full 1258. Train full with val=False.",
                    final_usage="Use final.yaml for 315-image evaluation only.",
                    content_digest_method="sha256 of sorted 'VOC_ID sha256(file bytes)\\n' records",
                    content_sha256={k: v.hexdigest() for k, v in archives.items()})
    atomic_write(output / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "split", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.dataset, args.split, args.output)
    print(json.dumps({k: (v["images"], v["instances"]) for k, v in result["splits"].items()}), flush=True)


if __name__ == "__main__":
    main()
