"""Export an experiment brief and a separately verified, lossless tensor replacement archive."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NAMES = {"baseline": "原权重联合推理", "cls": "仅分类头", "det": "仅检测头",
         "seg": "仅分割头", "all_heads": "三个任务头叠加"}
BACK_NAMES = {"small_thin":"小目标与细结构", "crowded":"拥挤目标", "confusion":"外观混淆",
              "coverage":"尺度覆盖", "imaging":"成像条件", "task_preserve":"跨任务保护"}
VOC = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 显示器".split()
EDITS = ("cls", "det", "seg", "all_heads")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def bits_equal(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and
            torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                        b.contiguous().reshape(-1).view(torch.uint8)))


def restore_state(source, z, manifest, name):
    """Restore the tensor values, dtypes, shapes and checkpoint metadata."""
    tensors = dict(source["model"])
    for key, entry in manifest["models"][name]["members"].items():
        arr = np.load(io.BytesIO(z.read(entry)), allow_pickle=False)
        t = torch.from_numpy(arr)
        if t.dtype != tensors[key].dtype or t.shape != tensors[key].shape:
            raise ValueError(f"Incompatible replacement for {name}/{key}")
        tensors[key] = t
    return {"model": tensors, "args": source["args"], "epoch": source["epoch"],
            **manifest["models"][name]["metadata"]}


def pack_weights(root, summary, base_path):
    if sha(base_path) != summary["cloud"]["baseline_sha256"]:
        raise ValueError("Base checkpoint hash differs from the experiment source")
    base = state(base_path)
    out = root / "cloud_head_weights.zip"
    temp = out.with_suffix(".partial")
    manifest = {"base_sha256": summary["cloud"]["baseline_sha256"], "models": {},
                "restore": "Extract export_heads.py, then run python export_heads.py restore --base ORIGINAL.pth --archive cloud_head_weights.zip --name all_heads --output restored.pth"}
    seen = {}
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as z:
        z.write(Path(__file__), "export_heads.py")
        for name in EDITS:
            path = root / "权重" / (name + ".pth")
            check = summary["weight_checks"][name]
            if sha(path) != check["sha256"]:
                raise ValueError(f"Complete checkpoint hash mismatch: {name}")
            cp = state(path)
            if cp["model"].keys() != base["model"].keys() or cp["args"] != base["args"] or cp["epoch"] != base["epoch"]:
                raise ValueError(f"Checkpoint layout does not match base for {name}")
            members = {}
            for key, t in cp["model"].items():
                if bits_equal(base["model"][key], t):
                    continue
                if key not in check["changed"] or not key.startswith("heads."):
                    raise ValueError(f"Unrecorded parameter change in {name}/{key}")
                buf = io.BytesIO()
                np.save(buf, t.contiguous().numpy(), allow_pickle=False)
                payload = buf.getvalue()
                digest = hashlib.sha256(payload).hexdigest()
                entry = f"tensors/{digest}.npy"
                if digest not in seen:
                    z.writestr(entry, payload)
                    seen[digest] = entry
                members[key] = entry
            if members.keys() != check["changed"].keys():
                raise ValueError(f"Replacement keys differ from verified changes for {name}")
            manifest["models"][name] = {"members": members, "original_file_sha256": check["sha256"],
                "metadata": {k: v for k, v in cp.items() if k not in ("model", "args", "epoch")}}
            del cp
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with ZipFile(temp) as z:
        actual = json.loads(z.read("manifest.json"))
        for name in EDITS:
            recovered = restore_state(base, z, actual, name)
            original = state(root / "权重" / (name + ".pth"))
            if recovered.keys() != original.keys() or any(recovered[k] != original[k] for k in recovered if k != "model"):
                raise ValueError(f"Restored metadata mismatch for {name}")
            if not all(bits_equal(t, original["model"][k]) for k, t in recovered["model"].items()):
                raise ValueError(f"Restored tensor mismatch for {name}")
            del recovered, original
    temp.replace(out)


def clean_rows(root, name):
    with gzip.open(root / "评估" / f"{name}_clean.jsonl.gz", "rt", encoding="utf-8") as stream:
        result = {}
        for line in stream:
            r = json.loads(line)
            if r["id"] in result:
                raise ValueError("Duplicate image ID")
            result[r["id"]] = (np.asarray(r["y"]), np.asarray(r["cls"], dtype=bool))
        return result


def class_changes(base, current):
    if current.keys() != base.keys():
        raise ValueError("Validation image mismatch")
    changes = {k: [] for k in ("recover", "lose", "remove_fp", "add_fp")}
    for i in sorted(base):
        y, prev = base[i]
        targets, now = current[i]
        if not np.array_equal(y, targets):
            raise ValueError(f"Label mismatch for {i}")
        for c in np.flatnonzero((y != 0) & (now != prev)):
            if y[c] == 1:
                kind = "recover" if now[c] else "lose"
            else:
                kind = "add_fp" if now[c] else "remove_fp"
            changes[kind].append(f"{i}（{VOC[c]}）")
    return changes


def table(cols, rows):
    return "\n".join(["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |",
                      *["| " + " | ".join(map(str, r)) + " |" for r in rows]])


def report(root, back, s, calibration):
    m = s["metrics"]
    baseline = m["baseline"]["mean"]
    for n in NAMES:
        if m[n]["n"] != s["val_n"]:
            raise ValueError(f"Wrong validation count for {n}")
    best = max(NAMES, key=lambda n: m[n]["mean"])
    cls, det, seg = [calibration[n] for n in ("cls","det","seg")]
    whole = [[NAMES[n], *(f"{m[n][k]:.4f}" for k in ("macro_f1","map50","miou","mean")),
              f"{m[n]['mean']-baseline:+.4f}"] for n in NAMES]
    lines = ["# 第 21 轮多任务模型的任务头空间权重编辑",
        f"在固定的 {s['val_n']} 张验证原图上，{NAMES[best]}的三项均分最高，为 **{m[best]['mean']:.4f}**。"
        f"三个头叠加得到 **{m['all_heads']['mean']:.4f}**，相对原权重联合推理为 **{m['all_heads']['mean']-baseline:+.4f}** 分。",
        "## 数据、推理与权重编辑",
        f"从第 21 轮同一检查点出发，只用 {s['train_n']} 张训练图中的标注校准三个编辑。"
        f"运行设备为 {s['cloud']['gpu']}，PyTorch {s['cloud']['torch']}。所有方案沿用同一组分类检测辅助、分类框与掩膜互证、检测框分数校准和分割联合修正规则。"
        "四种新权重分别复核；叠加版同时替换三组互不重叠的参数。三项指标均按百分制列示，综合分取等权平均。",
        f"**分类头。** 用 {cls['calibration_images']} 张训练图提取真实掩膜内、小目标同图背景和整图的 C5 特征。"
        f"小瓶子与小盆栽分别有 {cls['classes']['bottle']['usable_mask_pairs']} 和 {cls['classes']['pottedplant']['usable_mask_pairs']} 组可用前景／背景配对。"
        "用带正则的线性回归将局部响应拟合到原有整图分类器，只调整这两个类别的权重行和偏置。",
        f"**检测头。** 用 {len(det['calibration_ids'])} 张训练图，在极小框或高重叠框的 {det['target_sites']} 个 FCOS 目标位置校准，"
        f"另以 {det['anchor_sites']} 个位置约束不必要的变化。分类与四边回归末层的卷积核根据中心与水平、垂直邻域的差值更新。",
        f"**分割头。** 从 {seg['image_count']} 张训练图取椅子与沙发错分、低置信及需保护的位置。"
        f"两向错分采样数分别为 {seg['sites']['chair_error']} 和 {seg['sites']['sofa_error']}。"
        "用对称方向调整最后分类卷积的两行，保护其他类别及原本正确的高置信像素。",
        "## 全量结果",table(["权重","分类 Macro-F1","检测 mAP50","分割 mIoU","综合","综合变化"],whole)]
    aggregate = m["all_heads"]["mean"] - baseline
    independent = sum(m[n]["mean"] - baseline for n in ("cls","det","seg"))
    lines.append(f"三个头各自的综合变化相加为 {independent:+.4f} 分，实际叠加变化为 {aggregate:+.4f} 分。"
                 "联合规则同时使用多个头的输出，得分还受离散分类、检测排序和分割取最大值的影响。")
    subset = []
    errors = []
    paired = []
    details = []
    before = clean_rows(root, "baseline")
    if len(before) != s["val_n"]:
        raise ValueError("Classification archive image count mismatch")
    for n, title in NAMES.items():
        t = m[n]["targets"]
        fmt = lambda key: "/".join(map(str, t[key]))
        subset.append([title, fmt("small_cls"), fmt("tiny_detect"), fmt("crowd_detect"),
                       f"{t['small_seg_mean_iou_pct']:.4f}", f"{t['weak_cls_macro_f1']:.4f}"])
        errors.append([title,t["classification_fp"],t["classification_fn"],t["chair_as_sofa"],t["sofa_as_chair"],t["foreground_as_background"]])
        if n != "baseline":
            diff = class_changes(before, clean_rows(root, n))
            counts = [len(diff[k]) for k in ("recover","lose","remove_fp","add_fp")]
            audit = s["paired"][n]
            def split(key):
                a = audit[key]
                return f"+{a['gained_net_hits_in_images']} / −{a['lost_net_hits_in_images']}"
            paired.append([title,*counts,split("small_cls"),split("tiny_detect"),split("crowd_detect")])
            if n == "all_heads":
                for key,label in (("recover","找回正类"),("lose","新增漏报"),("remove_fp","消除误报"),("add_fp","新增误报")):
                    if diff[key]:
                        details.append(label + "可见 " + "、".join(diff[key][:2]))
    lines += ["## 目标尺度与拥挤场景",
        table(["权重","小目标分类命中","极小框命中","重叠框命中","小面积类平均 IoU（%）","四个弱类宏 F1"],subset),
        f"小目标分类按同类最大真值框占原图不足 5% 分组。极小框面积不足原图 1%，重叠框至少一半面积被另一真值框覆盖。"
        f"检测命中取置信度和 IoU 均至少 0.50。小面积分割组取可评像素中占比不足 1% 的 {m['baseline']['targets']['small_seg_n']} 个图像－类别，逐项等权平均。"
        "四个弱类为瓶子、椅子、餐桌和盆栽。",
        "## 两个方向的错误",
        table(["权重","分类误报","分类漏报","椅子→沙发像素","沙发→椅子像素","前景→背景像素"],errors),
        table(["相对原权重","找回正类","新漏正类","消除误报","新增误报","小目标分类图内净增／净失",
               "极小框图内净增／净失","重叠框图内净增／净失"],paired),
        "分类四项按同一图像、同一类别对齐，跳过困难标签。后三列先算每张图命中数的净变化，再分别累加增加和减少；同图内一增一减会抵消。",
        "。".join(details)+"。" if details else "三个头叠加后，所有非困难图像－类别的分类判定均与基线一致。",
        "## 四种成像干扰"]
    stress = []
    for k, label in (("dark","亮度乘 0.5"),("contrast","围绕 0.5 将对比度缩至 25%"),("blur","高斯模糊半径 2 像素"),("noise","高斯噪声标准差 0.12")):
        a = s["stress"][k]
        stress.append([label,f"{a['baseline']:.4f}",f"{a['all_heads']:.4f}",f"{a['all_heads']-a['baseline']:+.4f}"])
    lines += [table(["同图条件","原权重综合","三头叠加综合","同条件差值"],stress),
        "干扰条件在原图上人工施加，每种条件重用相同验证 ID。干扰表仅比较原权重与三个头叠加。",
        "## 与此前实验的关系"]
    old = []
    for n, label in BACK_NAMES.items():
        row = read(back / "评估" / (n + "_clean.json"))
        old.append([label,*(f"{row[k]:.4f}" for k in ("macro_f1","map50","miou","mean"))])
    lines += ["以下六行取自上轮骨干编辑的云端评估档案，采用同一验证集与联合推理配置。"
              "这些权重分别改变共享骨干，本轮四种权重则分别由第 21 轮原权重编辑任务头。",
              table(["上轮骨干编辑","分类","检测","分割","综合"],old),
              "此前《课程原图方法消融实验报告》全量 315 张的独立消融矩阵记录，原权重联合为 85.2261，"
              "仅改 FCOS 回归尺度为 85.2447，仅将分割背景偏置减 1 为 85.4129，同时修改两者为 85.4258。"
              "这些是历史候选的测量值。本轮检测卷积与椅子／沙发分割权重采用不同的参数和校准方法。",
              "同一课程验证集曾用于训练轮次选择和历史方法比较。表中变化描述该验证集；隐藏测试集成绩仍需另行评测。",
              "## 交付与复核",
              "cloud_head_summary.json 保存本轮汇总及逐图净得失，校准目录列出训练样本和各编辑的校准统计。"
              "四份完整权重的 SHA-256 见摘要中的 weight_checks。cloud_head_weights.zip 保存变动参数的编辑后完整张量、映射清单及还原程序。"
              "导出程序将每一份还原结果与完整检查点逐张量逐字节比对，并核对元数据。"
              "复原权重需要清单指定 SHA-256 的原始第 21 轮检查点。"]
    return "\n\n".join(lines)+"\n"


def export(root, back, base):
    summary_path = root / "cloud_head_summary.json"
    summary = read(summary_path)
    stats_files = [root / "校准" / (n + ".json") for n in EDITS[:3]]
    stats = {p.stem: read(p) for p in stats_files}
    body = report(root, back, summary, stats)
    pack_weights(root, summary, base)
    doc = root / "云端任务头空间权重编辑实验报告.md"
    doc.write_text(body, encoding="utf-8")
    brief = root / "cloud_brief_heads.zip"
    tmp = brief.with_suffix(".partial")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=9) as z:
        for p in [doc, summary_path, *stats_files]:
            z.write(p, p.relative_to(root).as_posix())
    tmp.replace(brief)
    encoded = base64.b64encode(brief.read_bytes()).decode("ascii")
    parts = [encoded[i:i+1500] for i in range(0,len(encoded),1500)]
    if len(parts) > 999:
        raise ValueError("Brief exceeds three-digit transfer numbering")
    wrapped = root / "cloud_brief_wrapped.txt"
    wrapped.write_text("".join(f"{i:03d} {chunk}\n" for i,chunk in enumerate(parts,1)), encoding="ascii")
    verify = "".join(line.split(" ",1)[1] for line in wrapped.read_text("ascii").splitlines())
    if base64.b64decode(verify,validate=True) != brief.read_bytes():
        raise ValueError("Wrapped brief failed round trip")
    print(f"brief={brief.name} bytes={brief.stat().st_size} parts={len(parts)} sha256={sha(brief)}",flush=True)
    print(f"weights=cloud_head_weights.zip sha256={sha(root/'cloud_head_weights.zip')}",flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["export","restore"], nargs="?", default="export")
    cli.add_argument("--root", type=Path, default=HERE)
    cli.add_argument("--back", type=Path, default=Path(os.getenv("WSP_BASE_CODE",HERE.parent/"联合推理_骨干权重编辑")))
    cli.add_argument("--base", type=Path, default=os.getenv("VOC_BASE"))
    cli.add_argument("--archive", type=Path, default=HERE/"cloud_head_weights.zip")
    cli.add_argument("--name", choices=EDITS)
    cli.add_argument("--output",type=Path)
    a = cli.parse_args()
    if a.base is None:
        cli.error("Supply --base or VOC_BASE")
    torch.set_num_threads(4)
    if a.mode == "export":
        export(a.root, a.back, a.base)
    else:
        if not a.name or not a.output:
            cli.error("Restoring requires --name and --output")
        if a.output.exists():
            cli.error("Choose an unused output file for the restored checkpoint")
        with ZipFile(a.archive) as z:
            manifest = json.loads(z.read("manifest.json"))
            if sha(a.base) != manifest["base_sha256"]:
                raise ValueError("Wrong base checkpoint")
            cp = restore_state(state(a.base),z,manifest,a.name)
        torch.save(cp,a.output)
        print(a.output)


if __name__ == "__main__":
    main()
