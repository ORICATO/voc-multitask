"""Reassemble phase A's archive only when every reused prediction file is hash-identical."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small_archive", type=Path)
    parser.add_argument("previous_output", type=Path, help="Verified ablation6 output directory")
    parser.add_argument("full_archive", type=Path)
    args = parser.parse_args()
    rows = {f"{v}_{s}.jsonl": f"original_{s}.jsonl" for v in ("baseline","selected") for s in ("dev","hold")}
    packed = io.BytesIO()
    with zipfile.ZipFile(args.small_archive) as z, zipfile.ZipFile(packed,"w",zipfile.ZIP_DEFLATED,compresslevel=8) as w:
        if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Invalid source ZIP")
        summary=json.loads(z.read("output/summary.json"))
        if summary["selected"] != "identity":
            raise ValueError("Only an identity winner qualifies")
        for name in z.namelist():
            if name in {"output/"+k for k in rows}:
                raise ValueError("Small archive unexpectedly has full or partial prediction files")
            w.writestr(name,z.read(name))
        for name, old in rows.items():
            data=(args.previous_output / old).read_bytes()
            if hashlib.sha256(data).hexdigest() != summary["artifacts"][name]:
                raise ValueError("Predictions failed exact SHA-256 comparison: "+name)
            w.writestr("output/"+name,data)
    with args.full_archive.open("xb") as f:
        f.write(packed.getvalue())
    print("All four rehydrated prediction files exactly match the latest cloud manifest.")


if __name__=="__main__":
    main()
