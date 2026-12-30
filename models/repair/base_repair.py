"""Restore an RGB batch [B, 3, H, W] in the range [0, 1]."""
import torch
import torch.nn as nn
class BaseRepairModel(nn.Module):

    def __init__(self):
        super().__init__()
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
