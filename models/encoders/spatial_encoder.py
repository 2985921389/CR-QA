"""Project each RGB image to one spatial token."""
import torch
import torch.nn as nn
import timm
class SpatialEncoder(nn.Module):

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        out_dim: int = 512,
    ):
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        backbone_dim = self.backbone.num_features
        self.proj = nn.Sequential(
            nn.Linear(backbone_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
    def forward(self, x):
        return self.proj(self.backbone(x)).unsqueeze(1)
