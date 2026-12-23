"""Build a one-paste launch for the course IDE and a compact downloadable result."""
import base64
import io
import sys
import textwrap
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/workspace/voc_epoch21_verify_20261204/clean_plant3_20261205"
LAUNCH = r'''#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
flock -x ../matrix8_eval_gpu.lock python -u run10.py
python - <<'PYRESULT'
from pathlib import Path
import json, zipfile
here=Path.cwd()
summary=json.loads((here/"output/summary.json").read_bytes())
assert "completed_utc" in summary and (here/"output/scores.csv").is_file()
name=here.name+"_results.zip"
with zipfile.ZipFile(here/name,"w",zipfile.ZIP_DEFLATED) as z:
    for path in sorted((here/"output").iterdir()):
        if path.is_file() and path.suffix in {".json",".csv",".pt"}:
            z.write(path,path.relative_to(here))
    for f in ("run10.py","seg10.py","det10.py","launch.sh","cloud.log"):
        z.write(here/f,f)
print("RESULT_ZIP",here/name,flush=True)
PYRESULT
base64 -w100 "$(basename "$PWD")_results.zip" > "results_b64.txt"
cp "results_b64.txt" "../.$(basename "$PWD")_result.tmp"
mv "../.$(basename "$PWD")_result.tmp" ../edit10_results_latest.txt
'''


def build():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for name in ("run10.py","seg10.py","det10.py"):
            src=(HERE/name).read_bytes()
            compile(src,name,"exec")
            z.writestr(name,src)
        z.writestr("launch.sh",LAUNCH)
    blob=buf.getvalue()
    encoded="\n".join(textwrap.wrap(base64.b64encode(blob).decode("ascii"),96))
    start=f"""from pathlib import Path
import base64, io, subprocess, tempfile, time, zipfile
parent=Path("{ROOT}")
assert parent.is_dir(), "Open the original course workspace"
work=Path(tempfile.mkdtemp(prefix="edit10_"+time.strftime("%Y%m%d_%H%M%S")+"_",
                          dir=parent))
data=base64.b64decode('''{encoded}''')
with zipfile.ZipFile(io.BytesIO(data)) as bundle:
    assert bundle.testzip() is None
    bundle.extractall(work)
with (work/"cloud.log").open("wb") as stream:
    proc=subprocess.Popen(["bash","launch.sh"],cwd=work,stdin=subprocess.DEVNULL,
                          stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
(parent/"edit10_current_dir.txt").write_text(work.name+"\\n")
print("EDIT10_STARTED",work,proc.pid,flush=True)
print("Follow progress with: tail -f",work/"cloud.log",flush=True)
"""
    compile(start,"launch_cloud_edit10.py","exec")
    return start,blob


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    start,code=build()
    (dest/"CloudStudio终端启动命令.txt").write_bytes(("python - <<'EDIT10_PY'\n"+start+"EDIT10_PY\n").encode())
    (dest/"launch_cloud_edit10.py").write_bytes(start.encode())
    (dest/"cloud_edit10_source.zip").write_bytes(code)
