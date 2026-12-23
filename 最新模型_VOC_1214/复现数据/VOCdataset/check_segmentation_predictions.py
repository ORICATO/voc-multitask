#!/usr/bin/env python3
"""实验五语义分割预测结果格式自查（Python 3.9+，依赖 Pillow）。

用法：python check_segmentation_predictions.py --data-root VOCdataset --pred-dir predictions
仅读取 split_test.txt、test/test_images/ 和预测 PNG，不读取真实标签。
退出码：0=格式通过，1=检查不通过，2=命令行或依赖错误。
"""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys


EXPECTED_IMAGES = 700
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Report:
    def __init__(self, max_show=50):
        self.max_show = max_show
        self.errors = 0
        self.messages = []

    def error(self, message):
        self.errors += 1
        if len(self.messages) < self.max_show:
            self.messages.append(message)

    def show(self):
        for message in self.messages:
            print(f"[错误] {message}")
        hidden = self.errors - len(self.messages)
        if hidden:
            print(f"另有 {hidden} 条错误未显示，可调大 --max-show。")
        print(f"{'检查不通过' if self.errors else '格式检查通过'}：{self.errors} 个错误。")


def load_ids(data_root, report):
    path = data_root / "split_test.txt"
    try:
        ids = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        report.error(f"无法读取 {path}：{exc}")
        return None
    if len(ids) != EXPECTED_IMAGES:
        report.error(f"split_test.txt 应有 {EXPECTED_IMAGES} 行，实际 {len(ids)} 行。")
    valid = []
    for line, image_id in enumerate(ids, 1):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
            report.error(f"split_test.txt 第 {line} 行：非法图像 ID {image_id!r}。")
        else:
            valid.append(image_id)
    for image_id, count in sorted(Counter(valid).items()):
        if count > 1:
            report.error(f"split_test.txt 中 ID {image_id} 重复 {count} 次。")
    return set(valid)


def image_size(path, report):
    from PIL import Image
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                report.error(f"{path.name}：原始测试图像的实际格式不是 JPEG。")
            size = image.size
            image.verify()
            return size
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        report.error(f"无法读取原始测试图像 {path}：{exc}")
        return None


def check_png(path, expected_size, report):
    """校验编码与全部像素；成功时返回原始类别索引的 256 桶直方图。"""
    from PIL import Image
    errors_before = report.errors
    try:
        with path.open("rb") as stream:
            header = stream.read(33)
        if (len(header) != 33 or header[:8] != PNG_SIGNATURE
                or header[8:12] != b"\x00\x00\x00\x0d" or header[12:16] != b"IHDR"):
            report.error(f"{path.name}：不是合法 PNG 文件头（空文件或伪装的 JPEG 等均不接受）。")
            return None
        # Pillow 会将低位深调色板 PNG 也解码成 P，必须检查实际 IHDR 位深。
        bit_depth = header[24]
        if bit_depth != 8:
            report.error(f"{path.name}：PNG 位深为 {bit_depth}，必须为 8 位。")
        with Image.open(path) as image:
            if image.format != "PNG":
                report.error(f"{path.name}：实际格式必须为 PNG。")
            if image.mode not in ("L", "P"):
                report.error(f"{path.name}：模式为 {image.mode}，仅允许 L 或 P。")
            if getattr(image, "n_frames", 1) != 1:
                report.error(f"{path.name}：必须为单帧 PNG，不接受多帧动画。")
            if expected_size is not None and image.size != expected_size:
                report.error(f"{path.name}：尺寸 {image.size} 与原图 {expected_size} 不一致（宽, 高）。")
            image.verify()  # 检查 PNG 数据块完整性和校验和。
        if report.errors != errors_before:
            return None
        with Image.open(path) as image:
            image.load()  # 实际解码全部像素，避免只读文件头而漏过损坏数据。
            # L/P 的直方图直接统计像素值/索引，不经过 RGB 转换，不重新编号。
            histogram = image.histogram()
        if len(histogram) != 256:
            report.error(f"{path.name}：解码结果不是 8 位二维类别图。")
            return None
        invalid = [i for i in range(21, 256) if histogram[i]]
        if invalid:
            details = ", ".join(f"{i}（{histogram[i]} 像素）" for i in invalid[:12])
            if len(invalid) > 12:
                details += f"，另有 {len(invalid) - 12} 种非法值"
            report.error(f"{path.name}：类别值必须在 0–20，发现 {details}；预测中不允许 255。")
            return None
        return histogram
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        report.error(f"{path.name}：PNG 无法完整读取：{exc}")
        return None


def check(data_root, pred_dir, report):
    expected = load_ids(data_root, report)
    if expected is None:
        return
    if not pred_dir.is_dir():
        report.error(f"预测目录不存在：{pred_dir}")
        return
    try:
        entries = list(pred_dir.iterdir())
    except OSError as exc:
        report.error(f"无法读取预测目录 {pred_dir}：{exc}")
        return
    filenames = {entry.name for entry in entries if entry.is_file()}
    wanted = {image_id + ".png" for image_id in expected}
    for name in sorted(wanted - filenames):
        report.error(f"缺少预测 PNG：{name}")
    for entry in sorted(entries):
        if not entry.is_file() or entry.name not in wanted:
            report.error(f"预测目录含多余文件或子目录：{entry.name}")
    passed, background, pixels = 0, 0, 0
    classes = set()
    for image_id in sorted(expected):
        original = data_root / "test" / "test_images" / f"{image_id}.jpg"
        size = image_size(original, report)
        if image_id + ".png" not in filenames:
            continue
        histogram = check_png(pred_dir / f"{image_id}.png", size, report)
        if histogram is not None and size is not None:
            passed += 1
            background += not any(histogram[1:21])
            pixels += sum(histogram)
            classes.update(i for i in range(21) if histogram[i])
    print(f"测试 ID：{len(expected)}；通过文件检查：{passed}；"
          f"其中全背景预测：{background}；已检查像素：{pixels}。")
    print(f"合法预测中出现的类别 ID：{', '.join(map(str, sorted(classes))) or '无'}。")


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
    parser.add_argument("--pred-dir", type=Path, default=Path("predictions"),
                        help="预测 PNG 目录（默认 predictions）")
    parser.add_argument("--max-show", type=positive_int, default=50,
                        help="最多显示的错误条数，仍统计全部错误（默认 50）")
    args = parser.parse_args(argv)
    try:
        import PIL.Image  # noqa: F401
    except ImportError:
        print("缺少 Pillow，请运行：python -m pip install Pillow", file=sys.stderr)
        return 2
    report = Report(args.max_show)
    check(args.data_root, args.pred_dir, report)
    report.show()
    print("格式通过不代表预测正确；脚本不能判断类别语义、空间对齐或数据使用合规性。")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
