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
FILES = ("run4.py", "diagnostic4.py", "editor4.py")
LAUNCH = """#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
python -u run4.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
out = Path("output")
assert out.is_dir()
with zipfile.ZipFile("round4_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.rglob("*")):
        if f.is_file() and not f.name.endswith("_edited.pt"):
            z.write(f)
    z.write("cloud.log")
    for name in ("run4.py","editor4.py","diagnostic4.py","launch.sh"):
        z.write(name)
PY
base64 -w100 round4_results.zip > round4_results_b64.txt
cp round4_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../round4_results_latest.txt
"""


def command():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            path = HERE / name
            data = path.read_bytes()
            if not data:
                raise ValueError(f"{name} is empty")
            compile(data, name, "exec")
            z.writestr(name, data)
        z.writestr("launch.sh", LAUNCH)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    bootstrap = ("from pathlib import Path; import base64, io, zipfile, subprocess, tempfile, time; "
                 "root=Path.cwd(); p=Path(tempfile.mkdtemp(prefix='round4_'+time.strftime('%Y%m%d_%H%M%S')+'_',dir=root)); "
                 f"zipfile.ZipFile(io.BytesIO(base64.b64decode('{encoded}'))).extractall(p); "
                 "log=(p/'cloud.log').open('wb'); "
                 "proc=subprocess.Popen(['bash','launch.sh'],cwd=p,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); "
                 "(root/'round4_current_dir.txt').write_text(p.name+'\\n'); print('ROUND4_STARTED',p,proc.pid)")
    return "cd " + shlex.quote(ROOT) + " && python -c " + shlex.quote(bootstrap)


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
        self.send_body(200, PAGE.replace("<h1>接收实验 ZIP</h1>", "<h1>小盆栽误报约束实验传输</h1>" + box).encode(), "text/html; charset=utf-8")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 18747), Bridge) as srv:
        srv.local_host = "127.0.0.1:18747"
        srv.destination = HERE / "retrieved.zip"
        srv.serve_forever()
