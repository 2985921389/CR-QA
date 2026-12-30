"""Smooth channels independently and restore half of the high-frequency detail."""

import torch
import torch.nn.functional as F
from .base_repair import BaseRepairModel
class DummyRepairModel(BaseRepairModel):
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        pad = self.kernel_size // 2

        weight = torch.ones(
            c, 1, self.kernel_size, self.kernel_size,
            device=x.device, dtype=x.dtype,
        ) / (self.kernel_size * self.kernel_size)

        smoothed = F.conv2d(x, weight, padding=pad, groups=c)

        detail = x - smoothed
        x_hat = (smoothed + 0.5 * detail).clamp(0.0, 1.0)
        return x_hat
