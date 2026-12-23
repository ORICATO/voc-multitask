#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p outputs
exec 9>outputs/run.lock
flock -n 9
python -B -u train_teacher.py audit
for task in classification segmentation; do
  python -B -u train_teacher.py train --task "$task" 2>&1 | tee -a "outputs/$task"_train.log
  python -B -u train_teacher.py verify --task "$task" 2>&1 | tee -a "outputs/$task"_verify.log
done
python -B -u report_dev.py
cd outputs
find . -type f ! -name SHA256SUMS ! -name run.lock ! -name nohup.log ! -name '*.partial' -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
