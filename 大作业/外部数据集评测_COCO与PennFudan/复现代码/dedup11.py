"""Screen external evaluation images against every course image before reporting scores."""
import argparse
import csv
import hashlib
import json
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


COS = np.cos(np.pi * np.arange(8)[:, None] * (np.arange(32)[None, :] + .5) / 32)
COS[0] /= math.sqrt(2)


def phash(thumb):
    grey = np.asarray(thumb.convert("L"), dtype=float)
    freq = (COS @ grey @ COS.T).ravel()[1:]
    return int.from_bytes(np.packbits(freq > np.median(freq)).tobytes(), "big")


def features(path):
    path = Path(path)
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        dims = rgb.size
        decoded = hashlib.sha256(struct.pack(">II", *dims) + rgb.tobytes()).hexdigest()
        thumb = rgb.resize((32,32), Image.Resampling.LANCZOS)
        mirror = ImageOps.mirror(thumb)
        miniature = np.asarray(thumb, dtype=np.int16)
        ph, ph_flip = phash(thumb), phash(mirror)
    return dict(path=path, digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                rgb=decoded, ratio=dims[0]/dims[1], ph=ph, ph_flip=ph_flip, thumb=miniature)


def run(course, images, destination, n_expected, filenames=None):
    paths = sorted(list((course/"trainval/trainval_images").glob("*.jpg")) +
                   list((course/"test/test_images").glob("*.jpg")))
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Unexpected course image inventory")
    external = sorted(images.glob("*.jpg")) if filenames is None else [images / x for x in filenames]
    if len(external) != n_expected or len({p.stem for p in external}) != len(external):
        raise ValueError(f"Expected {n_expected} external images, got {len(external)}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        source = list(pool.map(features, paths))
        target = list(pool.map(features, external))
    matches = []
    for t in target:
        for s in source:
            if t["digest"] == s["digest"]:
                kind = "file_sha256"
            elif t["rgb"] == s["rgb"]:
                kind = "decoded_rgb_sha256"
            elif abs(t["ratio"] / s["ratio"] - 1) <= .02:
                # Choose a candidate orientation, then confirm low photometric distance.
                a, b = (s["ph"]^t["ph"]).bit_count(), (s["ph"]^t["ph_flip"]).bit_count()
                if min(a,b)>8:
                    continue
                thumb = t["thumb"] if a <= b else t["thumb"][:,::-1]
                mae = np.abs(thumb - s["thumb"]).mean()
                if mae > 6:
                    continue
                kind = "near_thumbnail" if a <= b else "near_thumbnail_mirrored"
            else:
                continue
            matches.append({"external_id":int(t["path"].stem),"course_id":s["path"].stem,
                            "course_split":s["path"].parent.name,"reason":kind})
    excluded = sorted({m["external_id"] for m in matches})
    destination.mkdir(parents=True, exist_ok=True)
    (destination/"excluded_ids.txt").write_text("".join(f"{i}\n" for i in excluded), encoding="utf-8")
    with (destination/"matches.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("external_id","course_id","course_split","reason"))
        writer.writeheader()
        writer.writerows(matches)
    manifest="".join(f"{int(t['path'].stem)} {t['digest']}\n" for t in target)
    (destination/"external_images_sha256.txt").write_text(manifest,encoding="utf-8",newline="\n")
    out=dict(course_images=len(source), course_trainval=sum(p.parent.name=="trainval_images" for p in paths),
             course_test=sum(p.parent.name=="test_images" for p in paths),external_original=len(target),
             n_excluded=len(excluded),n_kept=len(target)-len(excluded),matches=matches,
             image_manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
             rule="Identical file or decoded RGB including dimensions, or <=2% aspect-ratio difference, low-frequency DCT pHash Hamming<=8 and 32x32 RGB mean absolute difference<=6 (also checking horizontal reflection). No guarantee for crops or other source overlap.")
    (destination/"overlap.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in ("matches","rule")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("course","images","destination"):
        p.add_argument(arg,type=Path)
    p.add_argument("--expected",type=int,default=5000)
    p.add_argument("--files",type=Path,help="Explicit newline-separated file names, if using a prespecified subset")
    a=p.parse_args()
    files=a.files.read_text(encoding="utf-8-sig").splitlines() if a.files else None
    run(a.course,a.images,a.destination,a.expected,files)
