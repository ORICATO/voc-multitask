"""ConvNeXt V2-Base wrapper: one forward -> C2..C5 (128/256/512/1024 @ 4/8/16/32)."""
import timm
import torch
from torch import nn
from safetensors.torch import load_file


class ConvNeXtV2Backbone(nn.Module):
    def __init__(self, weights_path=None, pretrained=True):
        super().__init__()
        model = timm.create_model("convnextv2_base.fcmae_ft_in22k_in1k",
                                  pretrained=False, num_classes=1000)
        if pretrained:
            if not weights_path:
                raise ValueError("weights_path is required when pretrained=True")
            state = load_file(weights_path)
            missing, unexpected = model.load_state_dict(state, strict=False)
            missing = [k for k in missing if not k.startswith("head.")]
            if missing:
                raise RuntimeError(f"missing backbone weights: {missing[:5]} ({len(missing)})")
            if unexpected:
                print("unexpected keys:", unexpected[:5], flush=True)
        self.stem = model.stem
        self.stages = model.stages
        self.out_channels = (128, 256, 512, 1024)
        self.strides = (4, 8, 16, 32)

    def forward(self, images):
        x = self.stem(images)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


def build_backbone(weights_path, pretrained=True):
    return ConvNeXtV2Backbone(weights_path, pretrained)
