"""Train the image regressor with balanced quality losses."""
import torch
from losses.quality_losses import BalancedQualityLoss

class CRQATrainer:
    def __init__(self, model, optimizer, device, mae_weight, rank_weight, plcc_weight):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.criterion = BalancedQualityLoss(mae_weight, rank_weight, plcc_weight).to(device)

    def train_one_epoch(self, dataloader, epoch):
        self.model.train()
        self.model.repair_model.eval()
        total = 0.0
        for batch in dataloader:
            self.optimizer.zero_grad(set_to_none=True)
            scores = self.model(batch["images"].to(self.device), batch["prompts"])["score"]
            loss, _ = self.criterion(scores, batch["mos"].to(self.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            total += loss.item()
        return total / max(len(dataloader), 1)
