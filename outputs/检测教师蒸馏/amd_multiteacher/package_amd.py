"""Package a self-contained experiment for the user's blank AMD work area."""

import argparse
import hashlib
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BEST = "最优模型权重_第21轮_综合85.4258.zip"


def sources(course):
    baseline = "基线（不包括权重）"
    joint = "三任务综合优化_单次前向"
    for path in (course / baseline / "_train").rglob("*.py"):
        if "__pycache__" not in path.parts:
            yield path, "src/project/" + path.relative_to(course).as_posix()
    yield course / joint / "overall_rules.py", f"src/project/{joint}/overall_rules.py"
    for path in (REPO / "voc_lab5").glob("*.py"):
        if not path.name.startswith("test_"):
            yield path, "src/voc_lab5/" + path.name
    for directory in ("selective", "yolo26_feature_kd", "yolo26_full_kd", "yolo26_kd", "yolo26_teacher"):
        for path in (HERE.parent / directory).glob("*.py"):
            if not path.name.startswith("test_"):
                yield path, f"src/legacy/{directory}/{path.name}"
    for path in HERE.parent.glob("*.py"):
        yield path, "src/legacy/" + path.name
    yield REPO / "outputs/联合推理_骨干权重编辑/run_wsp.py", "src/legacy/run_wsp.py"
    for path in HERE.glob("*"):
        if path.suffix in (".py", ".sh") and path.name != Path(__file__).name:
            yield path, "src/amd_multiteacher/" + path.name


def inputs(course, data, yolo):
    split = HERE.parent / "CloudStudio_T4/完整1258图教师/split.json"
    yield data, "incoming/voc_trainval.tar"
    yield course / "weights.zip", "incoming/weights.zip"
    yield course / BEST, "incoming/" + BEST
    yield split, "incoming/split.json"
    yield yolo, "incoming/yolo26l.pt"


def build(path, files):
    temp = path.with_suffix(".partial")
    with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
        for file, name in files:
            compressed = zipfile.ZIP_DEFLATED if file.suffix in (".py", ".sh", ".json") else zipfile.ZIP_STORED
            archive.write(file, name, compress_type=compressed)
    with zipfile.ZipFile(temp) as archive:
        broken = archive.testzip()
        if broken:
            raise RuntimeError(f"Corrupt upload archive member: {broken}")
    temp.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(path, path.stat().st_size, digest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--course", "--data", "--yolo", "--out"):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    code = list(sources(args.course))
    build(args.out / "AMD_EXPERIMENT_CODE.zip", code)
    build(args.out / "AMD_VOC_EXPERIMENT.zip", [*inputs(args.course, args.data, args.yolo), *code])


if __name__ == "__main__":
    main()
