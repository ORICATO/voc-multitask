#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
(
    flock -n 9 || exit 0
    test -s run/teacher/best.pth
    python -u compare_val315.py
    python - <<'PY'
import hashlib,json,base64,zipfile
from pathlib import Path
r=Path("run")
d=json.loads((r/"compare_val315.json").read_bytes())
l=["# 教师与多任务模型在 315 张课题验证图上的对照","",
   "使用固定验证 ID。教师为第 18 轮检测检查点，采用 640 输入及原生 FCOS 输出。多任务组为此前的第 21 轮骨干及任务头校准权重，采用 512 输入，一次前向得到原生检测和联合推理预测。","",
   "| 模型 | 检测 mAP50 | 全部命中 | 极小框命中 | 重叠框命中 | 误报 |",
   "|---|---:|---:|---:|---:|---:|"]
labels={"teacher_native":"检测教师，原生检测","A0_native":"当前最优模型，原生检测","A0_joint":"当前最优模型，联合推理"}
for k in labels:
    m=d["models"][k]
    l.append(f"| {labels[k]} | {m['map50']:.4f} | {m['TP']}/{m['TP']+m['FN']} | {m['tiny_hits']}/{m['tiny_total']} | {m['crowded_hits']}/{m['crowded_total']} | {m['FP']} |")
l+=["","命中与误报统一按置信度至少 0.50、同类 IoU 至少 0.50、每个标注框至多匹配一次计算。AP50 由检测候选的完整排序得到。",
    "这 315 张图未参与任何一方的梯度训练，曾用于多任务模型选轮次及后续编辑组合比较。训练条件不同，差值反映这两个已经训练好的配置。"]
p=r/"315张验证图检测对照.md"
p.write_text("\n".join(l)+"\n",encoding="utf-8")
out=r/"val315_brief.zip"
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
    for path in (r/"compare_val315.json",r/"compare_val315_instances.csv",p):
        z.write(path,path.name)
raw=out.read_bytes()
s=base64.b64encode(raw).decode()
(r/"val315_transfer.txt").write_text("\n".join(f"{i//3000:04d} {s[i:i+3000]}" for i in range(0,len(s),3000)))
print("VAL315_BRIEF",len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
print("\n".join(l[5:9]),flush=True)
PY
) 9>val315.lock
