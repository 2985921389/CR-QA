"""Resume image training from a saved checkpoint."""

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import CRQADataset, crqa_collate_fn
from models import CRQAModel
from engine import CRQATrainer, evaluate
from utils import set_seed, get_logger, save_checkpoint ,load_checkpoint

def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["experiment"]["seed"])
    output_dir = cfg["experiment"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    logger = get_logger("crqa", log_dir=output_dir)
    logger.info(f"Loaded config: {config_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_set = CRQADataset(
        csv_path=cfg["data"]["train_csv"],
        image_size=cfg["data"]["image_size"],
    )
    val_set = CRQADataset(
        csv_path=cfg["data"]["val_csv"],
        image_size=cfg["data"]["image_size"],
    )
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=crqa_collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=crqa_collate_fn,
        pin_memory=True,
    )

    model = CRQAModel(
        pretrained=cfg["model"].get("pretrained", True),
        repair_kwargs=cfg["model"].get("repair_kwargs"),
        repair_type=cfg["model"]["repair_type"],
        spatial_backbone=cfg["model"]["spatial_backbone"],
        fusion_dim=cfg["model"]["fusion_dim"],
        num_fusion_layers=cfg["model"]["num_fusion_layers"],
        num_heads=cfg["model"]["num_heads"],
        dropout=cfg["model"]["dropout"],
        use_text=cfg["model"]["use_clip_text"],
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    start_epoch = 0
    best_srcc = -1.0
    checkpoint_path = os.path.join(output_dir, "best_model.pth")

    if os.path.isfile(checkpoint_path):
        logger.info(f"Loading checkpoint: {checkpoint_path}")

        ckpt = load_checkpoint(checkpoint_path, model, optimizer, map_location=device)

        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        else:
            model.load_state_dict(ckpt)

        if optimizer is not None and "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])

            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)

        start_epoch = ckpt["epoch"] + 1

        if "metrics" in ckpt and "SRCC" in ckpt["metrics"]:
            best_srcc = ckpt["metrics"]["SRCC"]

        logger.info(f"Resuming at epoch {start_epoch}")
    else:
        logger.info("No checkpoint found. Starting at epoch 0")

    trainer = CRQATrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        mae_weight=cfg["train"]["loss"]["mae_weight"],
        rank_weight=cfg["train"]["loss"]["rank_weight"],
        plcc_weight=cfg["train"]["loss"]["plcc_weight"],
    )

    max_epochs = cfg["train"]["epochs"]

    for epoch in range(start_epoch, max_epochs):
        train_loss = trainer.train_one_epoch(train_loader, epoch)
        metrics, _, _ = evaluate(model, val_loader, device)
        logger.info(f"Epoch {epoch}: loss={train_loss:.4f}, metrics={metrics}")

        if metrics.get("SRCC", -1) > best_srcc:
            best_srcc = metrics["SRCC"]
            ckpt_path = os.path.join(output_dir, "best_model.pth")

            save_checkpoint(model, optimizer, epoch, metrics, ckpt_path)
            logger.info(f" Best model saved to {ckpt_path}")

        save_checkpoint(model, optimizer, epoch, metrics, os.path.join(output_dir, "last_model.pth"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/crqa_image.yaml")
    args = parser.parse_args()
    main(args.config)
