"""Ignore tied subjective scores when computing the pairwise margin loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F
class PairwiseRankLoss(nn.Module):

    def __init__(self, margin: float = 0.0):
        super().__init__()
        self.margin = margin
    def forward(self, pred, target):
        pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
        target_diff = target.unsqueeze(1) - target.unsqueeze(0)
        sign = torch.sign(target_diff)
        valid = sign != 0
        loss = F.relu(self.margin - sign * pred_diff)
        if valid.sum() > 0:
            return loss[valid].mean()
        return loss.mean() * 0.0
