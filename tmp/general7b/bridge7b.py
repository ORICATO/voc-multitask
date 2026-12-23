import base64
import html
import io
from pathlib import Path
import shlex
import sys
import zipfile
from http.server import ThreadingHTTPServer


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clean_plant_transfer"))
from local_receiver import Handler, PAGE

ROOT = "/workspace/voc_epoch21_verify_20261204/clean_plant3_20261205"
LAUNCH = """#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
python -u run7.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
out = Path("output")
assert (out / "summary.json").is_file()
with zipfile.ZipFile("general7b_results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=8) as z:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.stat().st_size < 24*1024**2:
            z.write(path)
    for name in ("cloud.log", "run7.py", "editor7.py", "launch.sh"):
        z.write(name)
PY
python - <<'PY'
import base64, json, os, textwrap
from pathlib import Path
root = Path.cwd()
parent = root.parent
bundle = (root / "general7b_results.zip").read_bytes()
encoded = base64.b64encode(bundle).decode("ascii")

def publish(name, content):
    final = parent / name
    stage = root / (name + ".tmp")
    stage.write_text(content, encoding="ascii")
    os.replace(stage, final)

def wrapped(piece):
    return "\\n".join(piece[i:i+100] for i in range(0,len(piece),100))+"\\n"

parts=[]
for i in range(0,len(encoded),640000):
    name = f"general7b_part_{len(parts):03d}.txt"
    chunk = wrapped(encoded[i:i+640000])
    (root/name).write_text(chunk,encoding="ascii")
    parts.append(name)
summary=json.loads((root/"output/summary.json").read_bytes())
sel=json.loads((root/"output/selection.json").read_bytes())
brief={"run":root.name,"parts":parts,"encoded_length":len(encoded),"finished_utc":summary["finished_utc"],"selected":summary["selected"],
       "scores":{v:{s:{m:{k:row[k] for k in ("macro_f1","mAP50","mIoU","mean")} for m,row in modes.items()} for s,modes in splits.items()} for v,splits in summary["scores"].items()},
       "candidate_dev_mean":{n:val["mean"] for n,val in sel["development"].items()},"base_reproduced":summary["baseline_within_0_001"]}
import hashlib
brief["archive_sha256"]=hashlib.sha256(bundle).hexdigest()
jsonbrief=json.dumps(brief,ensure_ascii=True,indent=2)
(root/"general7b_brief.json").write_text(jsonbrief,encoding="ascii")
publish("general7b_brief_latest.json",jsonbrief)
publish("general7b_results_latest.txt",wrapped(encoded))
PY
"""


def command():
    source = (HERE / "run7.py").read_bytes()
    if not source:
        raise ValueError("run7.py is empty")
    compile(source, "run7.py", "exec")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        editor = (HERE / "editor7.py").read_bytes()
        compile(editor, "editor7.py", "exec")
        z.writestr("editor7.py", editor)
        z.writestr("run7.py", source)
        z.writestr("launch.sh", LAUNCH)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    bootstrap = ("from pathlib import Path; import base64, io, zipfile, subprocess, tempfile, time; "
                 "root=Path.cwd(); p=Path(tempfile.mkdtemp(prefix='general7b_'+time.strftime('%Y%m%d_%H%M%S')+'_',dir=root)); "
                 f"zipfile.ZipFile(io.BytesIO(base64.b64decode('{encoded}'))).extractall(p); "
                 "log=(p/'cloud.log').open('wb'); "
                 "proc=subprocess.Popen(['bash','launch.sh'],cwd=p,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); "
                 "(root/'general7b_current_dir.txt').write_text(p.name+'\\n'); print('GENERAL7B_STARTED',p,proc.pid)")
    return shlex.join(["cd", ROOT]) + " && " + shlex.join(["python", "-c", bootstrap])


class Bridge(Handler):
    def do_GET(self):
        if self.path != "/" or self.headers.get("Host") != self.server.local_host:
            return self.send_error(404)
        try:
            cmd = command()
        except (FileNotFoundError, SyntaxError, ValueError):
            cmd = ""
        box = ('<label for="command">云端独立运行命令</label><textarea id="command" readonly rows="6">'
               + html.escape(cmd) + '</textarea>')
        self.send_body(200, PAGE.replace("<h1>接收实验 ZIP</h1>", "<h1>语义分割专项权重编辑实验传输</h1>" + box).encode(), "text/html; charset=utf-8")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 18752), Bridge) as srv:
        srv.local_host = "127.0.0.1:18752"
        srv.destination = HERE / "retrieved.zip"
        srv.serve_forever()
