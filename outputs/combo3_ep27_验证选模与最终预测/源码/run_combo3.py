import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import torch
from numpy._core.multiarray import scalar
from PIL import Image
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads, VOC_CLASSES


CHECKPOINT = "INIT-KD-FULLNEW_ep27.pth"


SHA256 = "dfc08b9149253201bcd9e3b44c997d0212125d18810f2cde16c8aee491c2675c"


def load_model(archive, device):
    with zipfile.ZipFile(archive) as source:
        member, = [name for name in source.namelist() if name.endswith("/" + CHECKPOINT)]
        raw = source.read(member)
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the final delivery record")
    numpy_types = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType,
                   np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(numpy_types):
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state["epoch"] + 1 != 27:
        raise ValueError("Unexpected checkpoint epoch")
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to(device), None


def xml_box(box, width, height):
    left, top, right, bottom = map(float, box)
    x1, y1 = max(1, math.floor(left) + 1), max(1, math.floor(top) + 1)
    x2, y2 = min(width, math.ceil(right)), min(height, math.ceil(bottom))
    if x1 < x2 and y1 < y2:
        return x1, y1, x2, y2
    return None


def export_image(folder, image_id, original_size, item):
    height, width = original_size
    if item["mask"].shape != (height, width) or item["mask"].dtype != np.uint8:
        raise ValueError(f"{image_id}: wrong mask size or dtype")
    Image.fromarray(item["mask"]).save(folder / "segmentation" / f"{image_id}.png")
    root = ET.Element("annotation")
    size = ET.SubElement(root, "size")
    for key, value in (("width", width), ("height", height), ("depth", 3)):
        ET.SubElement(size, key).text = str(value)
    omitted = 0
    for index in np.argsort(-item["scores"], kind="stable"):
        coords = xml_box(item["boxes"][index], width, height)
        if coords is None:
            omitted += 1
            continue
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = VOC_CLASSES[item["labels"][index] - 1]
        ET.SubElement(obj, "confidence").text = format(item["scores"][index], ".9g")
        box = ET.SubElement(obj, "bndbox")
        for key, value in zip(("xmin", "ymin", "xmax", "ymax"), coords, strict=True):
            ET.SubElement(box, key).text = str(value)
    ET.ElementTree(root).write(folder / "detection" / f"{image_id}.xml", encoding="utf-8", xml_declaration=True)
    return omitted