"""Verify and reassemble the original pretrained checkpoints from upload ZIPs."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    "classification": (
        "weights/convnextv2_large_22k_384_ema.pt", 791946517,
        tuple((f"{i + 1:02d}_ConvNeXtV2_Large_part{i}.zip", f"convnext.part{i}") for i in range(1, 4)),
    ),
    "segmentation": (
        "weights/segformer_b4/pytorch_model.bin", 256802365,
        (("05_SegFormer_B4.zip", "pytorch_model.bin"),),
    ),
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(data)
    return checksum.hexdigest()


def reassemble(folder, relative, total_bytes, parts, expected):
    target = ROOT / relative
    if target.is_file() and target.stat().st_size == total_bytes and digest(target) == expected:
        print(f"Verified existing {relative}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    with temporary.open("wb") as stream:
        for name, member in parts:
            with zipfile.ZipFile(folder / name) as archive:
                if archive.namelist() != [member]:
                    raise ValueError(f"{name} has unexpected ZIP contents")
                with archive.open(member) as block:
                    shutil.copyfileobj(block, stream, length=1024 * 1024)
    if temporary.stat().st_size != total_bytes or digest(temporary) != expected:
        raise ValueError(f"Original weight checksum or size did not match for {relative}")
    temporary.replace(target)
    print(f"Verified and prepared {relative}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-dir", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    official = json.loads((ROOT / "inputs/official.json").read_text(encoding="utf-8"))
    for task, (relative, size, parts) in FILES.items():
        reassemble(args.archives_dir, relative, size, parts, official["models"][task]["weight_sha256"])


if __name__ == "__main__":
    main()
