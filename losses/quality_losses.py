"""Normalize each loss by its exponential moving average before weighting."""
import torch
import torch.nn as nn
from .ranking_losses import PairwiseRankLoss

class MAELoss(nn.Module):
    def forward(self, pred, target):
        return torch.mean(torch.abs(pred - target))
class PLCCLoss(nn.Module):
    def forward(self, pred, target):
        if pred.numel() < 2:
            return pred.sum() * 0.0
        pred = pred - pred.mean()
        target = target - target.mean()
        pred = pred / (pred.std() + 1e-6)
        target = target / (target.std() + 1e-6)
        plcc = torch.mean(pred * target)
        return 1.0 - plcc

# ============================================================

# ============================================================
class BalancedQualityLoss(nn.Module):

    def __init__(self, mae_w=1.0, rank_w=1.0, plcc_w=0.5, ema=0.95):
        super().__init__()
        self.mae_w, self.rank_w, self.plcc_w = mae_w, rank_w, plcc_w
        self.ema = ema

        self.register_buffer("ema_mae", torch.tensor(1.0))
        self.register_buffer("ema_rank", torch.tensor(1.0))
        self.register_buffer("ema_plcc", torch.tensor(1.0))

        self.mae_fn = MAELoss()
        self.rank_fn = PairwiseRankLoss()
        self.plcc_fn = PLCCLoss()

    def _update_ema(self, buf, val):
        with torch.no_grad():

            if buf.device != val.device:
                buf = buf.to(val.device)

            buf.mul_(self.ema).add_(val.detach().abs() * (1 - self.ema))

    def forward(self, pred, target):
        l_mae = self.mae_fn(pred, target)
        l_rank = self.rank_fn(pred, target)
        l_plcc = self.plcc_fn(pred, target)

        if self.training:
            self._update_ema(self.ema_mae, l_mae)
            self._update_ema(self.ema_rank, l_rank)
            self._update_ema(self.ema_plcc, l_plcc)

        total_loss = (
                self.mae_w * l_mae / (self.ema_mae + 1e-6) +
                self.rank_w * l_rank / (self.ema_rank + 1e-6) +
                self.plcc_w * l_plcc / (self.ema_plcc + 1e-6)
        )

        return total_loss, {
            "mae": l_mae.item(),
            "rank": l_rank.item(),
            "plcc": l_plcc.item(),
            "ema_mae": self.ema_mae.item(),
            "ema_rank": self.ema_rank.item(),
            "ema_plcc": self.ema_plcc.item(),
        }
