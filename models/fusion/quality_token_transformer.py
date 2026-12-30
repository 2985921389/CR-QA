"""Fuse branch tokens and regress quality from the leading learnable token."""
import torch
import torch.nn as nn
class QualityTokenTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.quality_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.global_regressor = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )

        self.modality_embedding = nn.Embedding(6, dim)  # Keep checkpoint indices 4 (text) and 5 (quality).
    def forward(self, token_dict):
        """Return one quality score per image."""

        modality_to_id = {"orig": 0, "repair": 1, "delta": 2, "text": 4}
        all_tokens = []

        for name, tokens in token_dict.items():
            if tokens is None:
                continue
            mid = modality_to_id[name]
            mid_emb = self.modality_embedding(
                torch.full((1,), mid, dtype=torch.long, device=tokens.device)
            )  # [1, D]
            tokens = tokens + mid_emb.unsqueeze(0)
            all_tokens.append(tokens)
        tokens = torch.cat(all_tokens, dim=1)        # [B, N_total, D]
        b = tokens.shape[0]
        # Prepend one learnable quality token per image.
        q_token = self.quality_token.expand(b, -1, -1) + \
                  self.modality_embedding(torch.tensor([5], device=tokens.device))
        tokens = torch.cat([q_token, tokens], dim=1)
        encoded = self.encoder(tokens)
        global_token = encoded[:, 0]
        return self.global_regressor(global_token).squeeze(-1)
