#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

previous=/workspace/voc_epoch21_verify_20261204/yolo26_e21_transplant_20261208
pid=$(python - "$previous" <<'PY'
from pathlib import Path
import sys

found = []
for path in Path('/proc').glob('[0-9]*'):
    try:
        if str((path / 'cwd').readlink()) == sys.argv[1] and b'run.py' in (path / 'cmdline').read_bytes().split(b'\0'):
            found.append(path.name)
    except (OSError, PermissionError):
        continue
if len(found) > 1:
    raise SystemExit('More than one E21 training process found')
print(found[0] if found else '')
PY
)

restore() {
    if [[ -n "$pid" ]]; then
        kill -CONT "$pid" 2>/dev/null || true
    fi
}
trap restore EXIT
if [[ -n "$pid" ]]; then
    kill -STOP "$pid"
    echo BASELINE_PROCESS_PAUSED "$pid"
fi

savings=$(python - "$previous" <<'PY'
import json
from pathlib import Path
import sys

histories = Path(sys.argv[1]).glob('run/*/*/history.json')
seconds = sum(r['seconds'] for file in histories for r in json.loads(file.read_bytes()))
print(int(seconds) + 360)
PY
)
bash cloud_transplant.sh --benchmark-only --minimum-savings-seconds "$savings"
chosen=$(python -c 'import json; print(json.load(open("run/benchmark.json"))["chosen"])')
if [[ "$chosen" == 2 ]]; then
    echo BASELINE_PROCESS_RESUMED "$pid"
    exit 0
fi

bash cloud_transplant.sh --profile-only --physical-batch "$chosen"
chosen=$(python -c 'import json; print(json.load(open("run/profile.json"))["physical"])')
if (( chosen <= 2 )); then
    echo BASELINE_PROCESS_RESUMED "$pid"
    exit 0
fi

if [[ -n "$pid" ]]; then
    kill -TERM "$pid"
    kill -CONT "$pid"
    for ((attempt=0;attempt<30;attempt++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo PRIOR_PROCESS_DID_NOT_EXIT
        exit 1
    fi
    pid=''
fi
echo RESTARTING_ALL_ARMS_PHYSICAL_BATCH "$chosen"
bash cloud_transplant.sh --physical-batch "$chosen"
