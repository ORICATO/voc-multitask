#!/usr/bin/env python3
"""
学生自查脚本：检查 predictions/ 文件夹是否符合提交规范。

规则：
  - 每行两列：<图像ID> <标签>
  - 标签为 1 时：  "<图像ID>  1"   （两个空格）
  - 标签为 -1 时： "<图像ID> -1"   （一个空格）
  - 每行只报一个错，不重复报
  - 行数按文件实际总行数统计
  - ID顺序：逐行比对（某行标签错不影响ID对比）

用法：
  python check_predictions.py
"""

import os
from collections import Counter

CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
EXPECTED_LINES = 700
PRED_DIR = "predictions"
SPLIT_TEST = "split_test.txt"
MAX_SHOW = 1000


def check():
    errors = []

    if not os.path.isdir(PRED_DIR):
        print(f"❌ 找不到 {PRED_DIR}/ 文件夹")
        return False

    if not os.path.exists(SPLIT_TEST):
        print(f"❌ 找不到 {SPLIT_TEST}")
        return False

    with open(SPLIT_TEST) as f:
        expected_ids = [line.strip() for line in f if line.strip()]

    for cls in CLASSES:
        fname = f"{cls}_predictions.txt"
        fpath = os.path.join(PRED_DIR, fname)

        if not os.path.exists(fpath):
            errors.append(f"缺少文件: {PRED_DIR}/{fname}")
            continue

        with open(fpath, encoding="utf-8") as f:
            raw_lines = f.readlines()

        # ===== 行数检查：按文件实际行数 =====
        total_lines = len(raw_lines)
        # 允许文件末尾有一个空行
        if raw_lines and raw_lines[-1].strip() == "":
            total_lines -= 1

        if total_lines != EXPECTED_LINES:
            errors.append(
                f"{fname}: 行数错误，应为 {EXPECTED_LINES} 行，实际 {total_lines} 行"
            )

        # ===== 逐行检查（每行只报一个错）=====
        ids_in_file = []   # 记录每一行的 ID（不管标签是否合法）
        for lineno, raw in enumerate(raw_lines, 1):
            line = raw.rstrip("\n").rstrip("\r")

            # 空行（允许末尾一个空行）
            if line.strip() == "":
                if lineno == len(raw_lines):
                    continue
                errors.append(f"{fname} 第 {lineno} 行: 空行")
                continue

            # 1. Tab 字符
            if "\t" in line:
                errors.append(f"{fname} 第 {lineno} 行: 包含 Tab 字符（应用空格）")
                continue

            # 2. 行首空格
            if line != line.lstrip():
                errors.append(f"{fname} 第 {lineno} 行: 行首有多余空格")
                continue

            # 3. 行尾空格
            if line != line.rstrip():
                errors.append(f"{fname} 第 {lineno} 行: 行尾有多余空格")
                continue

            # 4. 切分（按任意空白）
            parts = line.split()

            # 4.1 列数检查
            if len(parts) != 2:
                errors.append(
                    f"{fname} 第 {lineno} 行: 列数错误（应为 2 列），实际 {len(parts)} 列: {repr(line)}"
                )
                # 列数不对，尽量取第一个 token 当作 ID
                if parts:
                    ids_in_file.append((lineno, parts[0]))
                else:
                    ids_in_file.append((lineno, ""))
                continue

            img_id, label = parts

            # 4.2 标签值检查（优先报标签错）
            if label not in ("1", "-1"):
                errors.append(
                    f"{fname} 第 {lineno} 行: 标签值非法（应为 1 或 -1），实际: {label}"
                )
                ids_in_file.append((lineno, img_id))
                continue

            # 4.3 空格数检查（标签合法时再检查空格数）
            # 标签为 1：  "<ID>  1"   两个空格
            # 标签为 -1： "<ID> -1"   一个空格
            if label == "1":
                if not line.endswith("  1") or line[:-3] != img_id:
                    errors.append(
                        f"{fname} 第 {lineno} 行: 格式错误（标签为 1 时应为两个空格）: {repr(line)}"
                    )
                    ids_in_file.append((lineno, img_id))
                    continue
            else:  # label == "-1"
                if not line.endswith(" -1") or line[:-3] != img_id:
                    errors.append(
                        f"{fname} 第 {lineno} 行: 格式错误（标签为 -1 时应为一个空格）: {repr(line)}"
                    )
                    ids_in_file.append((lineno, img_id))
                    continue

            # 该行完全合法
            ids_in_file.append((lineno, img_id))

        # ===== ID顺序检查：逐行一对一比对 =====
        # 只有当行数对得上时才检查（避免行数错时重复报错）
        if total_lines == EXPECTED_LINES:
            for k, (lineno, img_id) in enumerate(ids_in_file):
                if k >= len(expected_ids):
                    break
                if img_id != expected_ids[k]:
                    errors.append(
                        f"{fname}: 第 {lineno} 行图像ID不一致，"
                        f"期望 {expected_ids[k]}，实际 {img_id}"
                    )
                    break

    # ===== 输出 =====
    print("=" * 60)
    if not errors:
        print("✅ 格式检查通过！可以提交。")
        print(f"   predictions/ 中 20 个文件均符合规范。")
    else:
        print(f"❌ 格式检查失败，共发现 {len(errors)} 个错误：\n")
        for e in errors[:MAX_SHOW]:
            print(f"  - {e}")
        if len(errors) > MAX_SHOW:
            print(f"  ...（还有 {len(errors) - MAX_SHOW} 个未显示）")

        print("\n" + "-" * 60)
        print("📊 错误汇总：")
        print("-" * 60)

        type_counter = Counter()
        for e in errors:
            if "缺少文件" in e: type_counter["缺少文件"] += 1
            elif "行数错误" in e: type_counter["行数错误"] += 1
            elif "空行" in e: type_counter["空行"] += 1
            elif "Tab" in e: type_counter["Tab 字符"] += 1
            elif "行尾有多余空格" in e: type_counter["行尾多余空格"] += 1
            elif "行首有多余空格" in e: type_counter["行首多余空格"] += 1
            elif "列数错误" in e: type_counter["列数错误"] += 1
            elif "格式错误" in e: type_counter["格式错误（空格数不对）"] += 1
            elif "标签值非法" in e: type_counter["标签值非法"] += 1
            elif "图像ID" in e: type_counter["图像ID顺序错误"] += 1
            else: type_counter["其他"] += 1

        print("按错误类型：")
        for t, c in type_counter.most_common():
            print(f"  {t}: {c} 处")

        file_counter = Counter()
        for e in errors:
            file_counter[e.split(" ")[0]] += 1
        print("\n按文件：")
        for fname, c in file_counter.most_common():
            print(f"  {fname}: {c} 处错误")

        print("\n请修正以上问题后重新运行本脚本。")
    print("=" * 60)
    return len(errors) == 0


if __name__ == "__main__":
    check()