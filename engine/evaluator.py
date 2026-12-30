import torch
from tqdm import tqdm
from engine.metrics import compute_metrics
@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_pred, all_mos = [], []
    for batch in tqdm(dataloader, desc="Evaluate"):
        images = batch["images"].to(device)
        mos = batch["mos"].to(device)
        prompts = batch["prompts"]
        outputs = model(images, prompts)
        pred = outputs["score"]
        all_pred.extend(pred.detach().cpu().numpy().tolist())
        all_mos.extend(mos.detach().cpu().numpy().tolist())
    metrics = compute_metrics(all_pred, all_mos) if len(all_pred) > 1 else {}
    return metrics, all_pred, all_mos
