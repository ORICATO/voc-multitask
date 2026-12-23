#!/usr/bin/env python3
"""实验四预测格式自查（Python 3.9+，依赖 Pillow）。

python check_detection_predictions.py --data-root /path/to/VOCdataset \
    --pred-dir predictions

仅读取 split_test.txt、测试 JPG 和预测结果，不读取任何真实 XML 标签。
退出码：0=格式通过（可能有提示），1=检查不通过，2=命令行或依赖错误。
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


EXPECTED_IMAGES = 700
CLASSES = frozenset((
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
))


class Report:
    def __init__(self, max_show=50):
        self.max_show = max_show
        self.errors = 0
        self.warnings = 0
        self.messages = []

    def add(self, message, warning=False):
        if warning:
            self.warnings += 1
        else:
            self.errors += 1
        if len(self.messages) < self.max_show:
            self.messages.append(("提示" if warning else "错误", message))

    def show(self):
        for level, message in self.messages:
            print(f"[{level}] {message}")
        hidden = self.errors + self.warnings - len(self.messages)
        if hidden:
            print(f"另有 {hidden} 条消息未显示，可调大 --max-show。")
        print(f"{'未通过' if self.errors else '格式检查通过'}："
              f"{self.errors} 个错误，{self.warnings} 个提示。")


def load_ids(data_root, report):
    path = data_root / "split_test.txt"
    try:
        ids = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        report.add(f"无法读取 {path}：{exc}")
        return None
    if len(ids) != EXPECTED_IMAGES:
        report.add(f"split_test.txt 应有 {EXPECTED_IMAGES} 行，实际 {len(ids)} 行。")
    valid = []
    for line, image_id in enumerate(ids, 1):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
            report.add(f"split_test.txt 第 {line} 行：非法图像 ID {image_id!r}。")
        else:
            valid.append(image_id)
    for image_id, count in Counter(valid).items():
        if count > 1:
            report.add(f"split_test.txt 中 ID {image_id} 重复 {count} 次。")
    return set(valid)


def check_node(node, fields, where, report):
    """检查直接子节点的名称、数量及非字段内容，不依赖字段排列顺序。"""
    if Counter(child.tag for child in node) != Counter(fields):
        report.add(f"{where}：子节点应为 {', '.join(fields)}，且数量须一致。")
    if node.attrib:
        report.add(f"{where}：不应包含 XML 属性。")
    if (node.text or "").strip() or any((c.tail or "").strip() for c in node):
        report.add(f"{where}：节点间不能夹带说明文字。")


def leaf_text(node, field, where, report):
    leaves = node.findall(field)
    if len(leaves) != 1:
        return None  # 缺失或重复已由 check_node 报告。
    leaf = leaves[0]
    if len(leaf) or leaf.attrib:
        report.add(f"{where}/{field}：必须是无属性、无子节点的文本字段。")
        return None
    return (leaf.text or "").strip()


def integer_field(node, field, where, report):
    text = leaf_text(node, field, where, report)
    if text is None:
        return None
    if not re.fullmatch(r"[0-9]+", text) or len(text) > 10:
        report.add(f"{where}/{field}：应为非负十进制整数，实际 {text!r}。")
        return None
    return int(text)


def confidence_field(node, where, report):
    text = leaf_text(node, "confidence", where, report)
    if text is None:
        return None
    # 接受十进制及科学计数法，拒绝 NaN、Infinity、布尔值等文本。
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text):
        report.add(f"{where}/confidence：应为 [0, 1] 内的有限数值，实际 {text!r}。")
        return None
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 1:
        report.add(f"{where}/confidence：应为 [0, 1] 内的有限数值，实际 {text!r}。")
        return None
    return value


def image_size(path, report):
    from PIL import Image
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                report.add(f"{path.name}：测试图像实际格式不是 JPEG。")
            result = (*image.size, len(image.getbands()))
            image.verify()
            return result
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        report.add(f"无法读取测试图像 {path}：{exc}")
        return None


def check_xml(path, original_size, report):
    try:
        # 先明确按 UTF-8 解码，避免解析器接受其他编码的提交文件。
        root = ET.fromstring(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ET.ParseError, ValueError) as exc:
        report.add(f"{path.name}：XML 无法解析：{exc}")
        return None
    if root.tag != "annotation":
        report.add(f"{path.name}：根节点必须为 annotation。")
        return None
    objects = root.findall("object")
    check_node(root, ["size"] + ["object"] * len(objects), path.name, report)
    sizes = root.findall("size")
    if len(sizes) == 1:
        size = sizes[0]
        where = f"{path.name}/size"
        check_node(size, ["width", "height", "depth"], where, report)
        dimensions = tuple(integer_field(size, key, where, report)
                           for key in ("width", "height", "depth"))
        if None not in dimensions:
            if dimensions[0] < 1 or dimensions[1] < 1 or dimensions[2] != 3:
                report.add(f"{where}：宽高必须为正整数，depth 必须为 3。")
            if original_size is not None and dimensions != original_size:
                report.add(f"{where}：标注尺寸 {dimensions} 与原图 {original_size} 不一致。")
    counts = Counter()
    for index, obj in enumerate(objects, 1):
        where = f"{path.name}/object[{index}]"
        check_node(obj, ["name", "confidence", "bndbox"], where, report)
        confidence_field(obj, where, report)
        name = leaf_text(obj, "name", where, report)
        if name is not None:
            if name not in CLASSES:
                report.add(f"{where}/name：非法类别 {name!r}。")
            counts[name] += 1
        boxes = obj.findall("bndbox")
        if len(boxes) != 1:
            continue
        box = boxes[0]
        check_node(box, ["xmin", "ymin", "xmax", "ymax"], where + "/bndbox", report)
        coords = tuple(integer_field(box, key, where + "/bndbox", report)
                       for key in ("xmin", "ymin", "xmax", "ymax"))
        if None in coords:
            continue
        xmin, ymin, xmax, ymax = coords
        if not (1 <= xmin < xmax and 1 <= ymin < ymax):
            report.add(f"{where}：坐标 {coords} 不满足 1-based 闭区间及非退化要求。")
        if original_size is not None:
            width, height, _ = original_size
            if xmax > width or ymax > height:
                report.add(f"{where}：坐标 {coords} 超出原图 {width}×{height}。")
    for name, count in sorted(counts.items()):
        if count > 100:
            report.add(f"{path.name}：类别 {name!r} 有 {count} 个框，超过建议的 100 个。", warning=True)
    return len(objects)


def check(data_root, pred_dir, report):
    expected = load_ids(data_root, report)
    if expected is None:
        return
    if not pred_dir.is_dir():
        report.add(f"预测目录不存在：{pred_dir}")
        return
    try:
        entries = list(pred_dir.iterdir())
    except OSError as exc:
        report.add(f"无法读取预测目录 {pred_dir}：{exc}")
        return
    filenames = {entry.name for entry in entries if entry.is_file()}
    wanted = {image_id + ".xml" for image_id in expected}
    for name in sorted(wanted - filenames):
        report.add(f"缺少预测 XML：{name}")
    for entry in sorted(entries):
        if not entry.is_file() or entry.name not in wanted:
            report.add(f"预测目录含多余文件或子目录：{entry.name}")
    total, empty, parsed = 0, 0, 0
    for image_id in sorted(expected):
        size = image_size(data_root / "test" / "test_images" / (image_id + ".jpg"), report)
        if image_id + ".xml" not in filenames:
            continue
        count = check_xml(pred_dir / (image_id + ".xml"), size, report)
        if count is not None:
            parsed += 1
            total += count
            empty += count == 0
    print(f"测试 ID：{len(expected)}；已解析 XML：{parsed}；"
          f"预测目标：{total}；无检测图像：{empty}。")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="包含 split_test.txt 和 test/test_images/ 的 VOCdataset 路径")
    parser.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--max-show", type=positive_int, default=50,
                        help="最多显示的错误及提示数量（默认 50，汇总仍统计全部）")
    args = parser.parse_args(argv)
    try:
        import PIL.Image  # noqa: F401
    except ImportError:
        print("缺少 Pillow，请运行：python -m pip install Pillow", file=sys.stderr)
        return 2
    report = Report(args.max_show)
    check(args.data_root, args.pred_dir, report)
    report.show()
    print("本脚本仅检查格式；不能确认是否执行 NMS，"
          "也不能判断是否使用了测试标签或人工标注。")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
