"""Predict image quality from original, restored, residual and optional text features."""

import torch
import torch.nn as nn
from models.repair import build_repair_model
from models.encoders import (
    SpatialEncoder,
    DeltaEncoder,
    PromptEncoder,
    CLIPConsistencyBranch,
)
from models.fusion import QualityTokenTransformer
class CRQAModel(nn.Module):
    def __init__(
        self,
        repair_type: str = "dummy",
        repair_kwargs: dict = None,
        spatial_backbone: str = "convnext_tiny",
        fusion_dim: int = 512,
        num_fusion_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_text: bool = True,
        use_clip_consistency: bool = True,
        pretrained: bool = True,
        clip_name: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
    ):
        super().__init__()
        self.use_text = use_text
        self.use_clip_consistency = use_clip_consistency

        self.repair_model = build_repair_model(
            repair_type, **(repair_kwargs or {})
        )
        for p in self.repair_model.parameters():
            p.requires_grad = False

        # The two spatial encoders have independent parameters.
        self.orig_encoder    = SpatialEncoder(spatial_backbone, out_dim=fusion_dim, pretrained=pretrained)
        self.repair_encoder  = SpatialEncoder(spatial_backbone, out_dim=fusion_dim, pretrained=pretrained)
        self.delta_encoder   = DeltaEncoder("resnet18", out_dim=fusion_dim, pretrained=pretrained)

        if self.use_text:
            self.text_encoder = PromptEncoder(
                out_dim=fusion_dim,
                clip_name=clip_name,
                clip_pretrained=clip_pretrained,
            )
            if self.use_clip_consistency:

                # Share the frozen CLIP backbone with the prompt encoder.
                self.clip_consistency = CLIPConsistencyBranch(
                    out_dim=fusion_dim,
                    shared_text_encoder=self.text_encoder,
                )
        else:

            self.use_clip_consistency = False

        self.fusion = QualityTokenTransformer(
            dim=fusion_dim,
            num_layers=num_fusion_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.final_fusion = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

        with torch.no_grad():
            self.final_fusion[-1].bias.data.fill_(3.0)

    def forward(self, images, prompts=None):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images shaped [B, 3, H, W]")

        with torch.no_grad():
            repaired = self.repair_model(images)

        orig_feat     = self.orig_encoder(images)             # [B, 1, D]
        repair_feat   = self.repair_encoder(repaired)         # [B, 1, D]
        delta_feat    = self.delta_encoder(images, repaired)  # [B, 1, D]
        token_dict = {
            "orig":     orig_feat,
            "repair":   repair_feat,
            "delta":    delta_feat,
        }

        clip_extras = None
        if self.use_text and prompts is not None:
            text_feat = self.text_encoder(prompts).unsqueeze(1)  # [B, 1, D]
            token_dict["text"] = text_feat

            if self.use_clip_consistency:
                cons_token, clip_extras = self.clip_consistency(
                    images, repaired, prompts
                )

                token_dict["text"] = torch.cat(
                    [token_dict["text"], cons_token], dim=1
                )  # [B, 2, D]

        global_score = self.fusion(token_dict)
        score_input = global_score.unsqueeze(1)
        final_score = self.final_fusion(score_input).squeeze(-1)
        return {
            "score":            final_score,
            "global_score":     global_score,
            "repaired":         repaired,
            "clip_extras":      clip_extras,
        }
