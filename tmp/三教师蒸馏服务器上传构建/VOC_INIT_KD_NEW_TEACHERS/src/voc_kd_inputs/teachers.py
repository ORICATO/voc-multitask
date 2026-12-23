"""Load the verified VOC teachers without consulting external checkpoints."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from .voc_heads.classification import ClassificationHead
from .voc_heads.geometry import ImageGeometry
from .voc_heads.segmentation import SegmentationHead

BUNDLE = Path(__file__).resolve().parents[2]
CONVNEXT = "convnextv2_large.fcmae_ft_in22k_in1k_384"
INPUTS = {
    "classification": (384, Image.Resampling.BICUBIC),
    "segmentation": (512, Image.Resampling.BILINEAR),
}
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_protocol(bundle=BUNDLE):
    return json.loads((Path(bundle) / "configs" / "experiment.json").read_text(encoding="utf-8"))


class Teacher(nn.Module):
    def __init__(self, task, backbone, head):
        super().__init__()
        self.task = task
        self.backbone = backbone
        self.head = head

    def forward(self, inputs, geometry):
        if self.task == "classification":
            return self.head(self.backbone(inputs), geometry)
        stages = self.backbone(pixel_values=inputs, output_hidden_states=True, return_dict=True).hidden_states
        return self.head(stages)


def build_teacher(task, architecture):
    if task == "classification":
        import timm

        if architecture != {"name": CONVNEXT}:
            raise ValueError(f"Unexpected classification architecture {architecture}")
        source = timm.create_model(CONVNEXT, pretrained=False)
        backbone = nn.Sequential(source.stem, source.stages)
        head = ClassificationHead()
        head.classifier = nn.Linear(1536, 20)
    elif task == "segmentation":
        from transformers import SegformerConfig, SegformerModel

        backbone = SegformerModel(SegformerConfig.from_dict(architecture))
        sizes = [64, 128, 320, 512]
        if backbone.config.hidden_sizes != sizes or not backbone.config.reshape_last_stage:
            raise ValueError("Expected the four NCHW MiT-B4 feature maps")
        head = SegmentationHead()
        head.projections = nn.ModuleList(nn.Conv2d(channels, 128, 1) for channels in sizes)
    else:
        raise ValueError(f"{task!r} is not a transferred teacher")
    return Teacher(task, backbone, head)


def load_teacher(task, device="cpu", bundle=BUNDLE):
    """Verify checkpoint identity, load strictly and freeze the model in FP32."""
    if task not in INPUTS:
        raise ValueError(f"{task!r} is provided by the original server training run")
    protocol = read_protocol(bundle)
    record = protocol["teachers"][task]
    path = Path(bundle) / record["path"]
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Weight hash or size mismatch for {task}")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = saved["configuration"]
    if (config["task"] != task or saved["epoch"] != record["epoch"]
            or saved["score"] != record["validation"]["score"]
            or config["train_ids_sha256"] != protocol["split"]["train"]["sha256"]
            or config["validation_ids_sha256"] != protocol["split"]["validation"]["sha256"]):
        raise ValueError(f"Unexpected checkpoint metadata for {task}")
    model = build_teacher(task, config["architecture"])
    model.load_state_dict(saved["model"], strict=True)
    del saved
    if task == "classification" and torch.device(device).type == "cuda":
        model = model.to(device=device, memory_format=torch.channels_last)
    else:
        model = model.to(device=device)
    return model.float().eval().requires_grad_(False)


def prepare_views(task, images, flipped, device):
    """Recreate the direct RGB teacher resize, normalization and view geometry."""
    size, interpolation = INPUTS[task]
    flips = [flipped] * len(images) if isinstance(flipped, bool) else list(flipped)
    if not images or len(images) != len(flips):
        raise ValueError("Provide one flip flag per image in a nonempty batch")
    canvas = (size, size)
    geometry, views = [], []
    for image, flip in zip(images, flips, strict=True):
        geometry.append(ImageGeometry((image.height, image.width), canvas, canvas, (0, 0), bool(flip)))
        view = image.convert("RGB").resize(canvas, interpolation)
        if flip:
            view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        views.append(np.asarray(view, dtype=np.uint8))
    values = torch.from_numpy(np.stack(views)).to(device).permute(0, 3, 1, 2).float().mul_(1 / 255)
    values.sub_(values.new_tensor(MEAN).view(1, 3, 1, 1)).div_(values.new_tensor(STD).view(1, 3, 1, 1))
    return values, geometry


@torch.inference_mode()
def teacher_features(model, images, flipped=False):
    """Return original logits, the one requested feature tensor and view geometry."""
    device = next(model.parameters()).device
    values, geometry = prepare_views(model.task, images, flipped, device)
    captured = []
    if model.task == "classification":
        handle = model.head.classifier.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    else:
        handle = model.head.fuse.register_forward_hook(lambda module, args, value: captured.append(value))
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            logits = model(values, geometry)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one feature tensor for {model.task}")
    return logits, captured[0], geometry
