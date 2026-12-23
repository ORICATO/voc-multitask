import base64
import html
import io
from pathlib import Path
import shlex
import zipfile
from http.server import ThreadingHTTPServer

from bridge4 import Handler, HERE, PAGE, ROOT


FILES = ("extra4.py", "spatial4.py")
LAUNCH = """#!/usr/bin/env bash
set -euo pipefail
first="$PWD/../$(cat ../round4_current_dir.txt)"
export ROUND4_FIRST_DIR="$(cd "$first" && pwd -P)"
export PYTHONPATH="$ROUND4_FIRST_DIR:/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD; first run $ROUND4_FIRST_DIR"
python - <<'PY'
from pathlib import Path
import json, os
p = Path(os.environ["ROUND4_FIRST_DIR"])
assert p.parent == Path.cwd().parent and (p/"run4.py").is_file()
assert json.loads((p/"output/final.json").read_text())["dev_success"] is False
PY
python -u extra4.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
p = Path("output")
assert p.is_dir()
with zipfile.ZipFile("extra_results.zip","w",zipfile.ZIP_DEFLATED) as z:
    for f in sorted(p.rglob("*")):
        if f.is_file() and not f.name.endswith("_edited.pt"):
            z.write(f)
    for f in ("cloud.log","launch.sh","extra4.py","spatial4.py"):
        z.write(f)
PY
base64 -w100 extra_results.zip > extra_results_b64.txt
cp extra_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../round4_extra_results_latest.txt
"""


def command():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            data = (HERE / name).read_bytes()
            if not data:
                raise ValueError(f"{name} is empty")
            compile(data, name, "exec")
            z.writestr(name, data)
        z.writestr("launch.sh", LAUNCH)
    payload = base64.b64encode(buf.getvalue()).decode("ascii")
    bootstrap = ("from pathlib import Path; import base64, io, zipfile, subprocess, tempfile, time; "
                 "root=Path.cwd(); p=Path(tempfile.mkdtemp(prefix='round4_extra_'+time.strftime('%Y%m%d_%H%M%S')+'_',dir=root)); "
                 f"zipfile.ZipFile(io.BytesIO(base64.b64decode('{payload}'))).extractall(p); "
                 "log=(p/'cloud.log').open('wb'); "
                 "proc=subprocess.Popen(['bash','launch.sh'],cwd=p,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); "
                 "(root/'round4_extra_current_dir.txt').write_text(p.name+'\\n'); print('ROUND4_EXTRA_STARTED',p,proc.pid)")
    return "cd " + shlex.quote(ROOT) + " && python -c " + shlex.quote(bootstrap)


class Extra(Handler):
    def do_GET(self):
        if self.path != "/" or self.headers.get("Host") != self.server.local_host:
            return self.send_error(404)
        try:
            cmd = command()
        except (FileNotFoundError, SyntaxError, ValueError):
            cmd = ""
        box = ('<label for="command">补充实验运行命令</label><textarea id="command" readonly rows="6">'
               + html.escape(cmd) + '</textarea>')
        self.send_body(200, PAGE.replace("<h1>接收实验 ZIP</h1>", "<h1>补充实验传输</h1>" + box).encode(), "text/html; charset=utf-8")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 18748), Extra) as srv:
        srv.local_host = "127.0.0.1:18748"
        srv.destination = HERE / "extra_retrieved.zip"
        srv.serve_forever()
