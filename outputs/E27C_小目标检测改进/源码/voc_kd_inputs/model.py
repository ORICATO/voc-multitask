"""Single shared backbone + three heads, wrapped for DDP."""
from torch import nn


class MultiTaskModel(nn.Module):
    def __init__(self, backbone, heads):
        super().__init__()
        self.backbone = backbone
        self.heads = heads

    def forward(self, images, geometry):
        return self.heads(self.backbone(images), geometry)

    def compute_losses(self, outputs, targets, geometry):
        return self.heads.compute_losses(outputs, targets, geometry)
