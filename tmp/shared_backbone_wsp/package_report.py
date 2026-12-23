"""Verify the delivered state against Cloud Studio and render the reported comparison."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
import check_result as check

project = Path(sys.argv[1])
bucket = project / "results"
read = lambda name: json.loads((bucket / name).read_text(encoding="utf-8"))
final, baseline, selected, protocol = map(read, ("final.json", "baseline.json", "selection.json", "protocol.json"))
assert final["run_id"] == baseline["run_id"] == selected["run_id"] == check.hash_json(protocol)
assert final["selection_sha256"] == check.file_hash(bucket / "selection.json")
for name, digest in protocol["scripts"].items():
    assert check.file_hash(project / "复现程序" / name) == digest
assert len(list((bucket / "evaluations").rglob("*.json"))) == 28
for family, measurements in final["metrics"].items():
    name = "original" if family == "baseline" else selected["champions"][family]["candidate"]
    for condition, data in measurements.items():
        raw = read(f"evaluations/final/{family}/{name}/{condition}.json")
        assert raw["metrics"] == data
        check.check_scores(data, 315)

cloud_digest = final["checkpoint"]["sha256"]
direct = Path.home() / "Downloads" / "winner.pt"
complete_download = direct.exists() and check.file_hash(direct) == cloud_digest
source = direct if complete_download else Path(__file__).with_name("reassembled.pt")
model = check.checkpoint(source)
item = selected["champions"][selected["winner"]]
assert model["source_weights_sha256"] == protocol["weights_sha256"]
assert model["patch_sha256"] == item["patch_sha256"] and model["candidate"] == item["candidate"]
full = model["model"]
protected_hash = check.tensor_hash({k: v for k, v in full.items() if k not in check.KEYS})
edited_hash = check.tensor_hash({k: full[k] for k in check.KEYS})
assert protected_hash == selected["unmodified_state_sha256"] and edited_hash == item["patch_sha256"]
base_path = Path("tmp/epoch21_cloud_review/best_epoch21_model.pth")
assert check.file_hash(base_path) == protocol["weights_sha256"]
original = check.checkpoint(base_path)
assert set(original["model"]) == set(full) and original["args"] == model["args"]
diff_count = sum(int(torch.count_nonzero(original["model"][k] != full[k])) for k in check.KEYS)
assert diff_count == 6272
local_name = "第21轮_共享骨干编辑后.pt"
dest = project / local_name
shutil.copyfile(source, dest)
local_digest = check.file_hash(dest)
assert local_digest == check.file_hash(source)

keys = ("f1", "mAP50", "mIoU")
labels = {"clean": "原图", "contrast": "低对比度", "noise": "高斯噪声"}
models = {"baseline": "第 21 轮基线", "llm": "语言模型权重程序", "control": "固定规则"}
m = final["metrics"]
lines = [
    "# 修改共享骨干前后的三任务验证结果", "",
    "Cloud Studio Tesla T4 上，对第 21 轮基线及编辑后的检查点进行了 FP32 前向验证。每个检查点都对同一批 315 张图的三种输入完成了分类、检测和分割。本报告逐项比较收益和代价。", "",
    "| 输入 | 模型 | 分类 macro-F1（%） | 检测 mAP50（%） | 分割 mIoU（%） | 三项平均（%） |",
    "|---|---|---:|---:|---:|---:|"]
for cond, title in labels.items():
    b = [m["baseline"][cond][k] * 100 for k in keys]
    b.append(sum(b) / 3)
    for family, label in models.items():
        v = [m[family][cond][k] * 100 for k in keys]
        v.append(sum(v) / 3)
        cells = [f"{value:.3f}" if family == "baseline" else f"{value:.3f}（{value-b0:+.3f}）"
                 for value, b0 in zip(v, b)]
        lines.append("| " + " | ".join([title, label, *cells]) + " |")
lines += ["", "括号中的数值为相对同一输入条件下未编辑模型的百分点变化。三项平均为等权算术平均。", "",
          "## 如何解释", "",
          "语言模型程序修改了共享首层卷积的 6,144 个权重和 128 个偏置。检测在三种输入下均小幅提高，分类和分割均下降。原图上检测提高 0.100 个百分点，分类下降 0.203 个百分点，分割下降 0.166 个百分点。"
          "固定规则对照在三种输入上的三项指标均低于相应基线。单种子、单强度噪声的配对验证可以说明这批图片上的观测结果。", "",
          "在 192 张训练集开发图上，高斯噪声让三项分别下降 1.75、5.09、7.61 个百分点，因此选作编辑目标。"
          "48 张配对训练图用于构造语言模型提出的闭式调整。两组各检查四档强度，开发阶段各选出 25%。"
          "先前冻结的规则要求目标条件三项均有增益，当时八个候选都未达到门槛，两份排名靠前的模型仍按计划完成了验证。此处遵循后续说明，报告所有正负变化。"
          "315 张图在本轮编辑和选参时留出，曾参与原模型选取第 21 轮。", "",
          "## 模型与核验", "",
          f"- 本地完整检查点为 [{local_name}]({local_name})。模型权重写在 model 字段，可由基线架构严格加载。",
          "- 云端实际验证的完整检查点为 /workspace/voc_epoch21_verify_20261204/shared_wsp_20261205/results/winner.pt。",
          f"- 云端完整文件 SHA-256 为 `{cloud_digest}`。本地完整文件 SHA-256 为 `{local_digest}`。",
          "- " + ("本地文件来自云端完整文件，二者字节指纹一致。" if complete_download else
                   "本地文件由原第 21 轮权重与云端补丁重建。已核对所有 state_dict 键、编辑张量指纹及其余参数和缓冲区的联合指纹，均与云端实际验证模型一致。本地 PyTorch 重新序列化后，完整文件指纹相应不同。"),
          "- [逐条件原始成绩](results/final.json) · [云端独立核验](results/independent_audit.md) · [冻结的选参记录](results/selection.json) · [实验约定与复现](实验约定与复现.md)"]
(project / "修改前后验证对照.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
print("Verified", len(full), "state entries,", diff_count, "changed parameters;", local_digest)
print("\n".join(lines[4:16]))
