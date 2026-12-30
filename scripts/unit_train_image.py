"""Train jointly on image datasets and validate each one independently."""

import os
import sys

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import yaml
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import CRQADataset, crqa_collate_fn, MultiDatabaseDataset, BalancedBatchSampler
from models import CRQAModel
from engine import CRQATrainer, evaluate
from utils import set_seed, get_logger, save_checkpoint

def get_loss_weights(epoch, warmup_epochs=3):
    if epoch < warmup_epochs:

        progress = epoch / warmup_epochs
        return {
            "rank": 1.0,
            "mae": 0.0 + progress * 0.3,
            "plcc": 0.0 + progress * 0.5,
        }
    else:
        return {"mae": 0.3, "rank": 1.0, "plcc": 0.5}

def main(config_path: str, resume=False):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Verify these dataset statistics against the training splits before fitting.
    DB_STATS = {
        'koniq10k': {'mean': 3.1632943237761304, 'std':  0.5507408788344921},
        'PIPAL': {'mean': 1449.0717165086205, 'std': 119.55417652417184},
        'csiq': {'mean': 0.3507413394919168, 'std': 0.2626848087346084},
        'live': {'mean': 36.80655286777921, 'std': 27.339709851445146},
        'clive': {'mean': 55.401325003442345, 'std': 20.30521435910292},
        'bid': {'mean': 2.937572441364605, 'std':  1.2625635491786784},
        'kadid10k': {'mean': 3.0326330864197533, 'std': 1.0826796202963562},

    }

    set_seed(cfg["experiment"]["seed"])
    output_dir = cfg["experiment"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    logger = get_logger("crqa", log_dir=output_dir)
    logger.info(f"Loaded config: {config_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    use_multi_db = cfg["data"].get("multi_db", False)

    if use_multi_db:
        logger.info("[Train] Training on multiple datasets")
        train_set = MultiDatabaseDataset(
            db_configs=cfg["data"]["databases"],
            image_size=cfg["data"]["image_size"],
            db_stats=DB_STATS
        )

        # else:

        sampler_name = cfg["data"].get("sampler", "random").lower()
        logger.info(f"  [Data] Sampler: {sampler_name}")
        if sampler_name == "balanced":

            # train_sampler = BalancedBatchSampler(

            # )

            # weights = [16.83, 9.76, 1, 1.96] # bathsize 32
            weights = cfg["data"].get("weights", train_set.lengths)
            train_sampler = BalancedBatchSampler(
                train_set.lengths,
                cfg["data"]["batch_size"],
                weights=weights
            )

            train_loader = DataLoader(
                train_set,
                batch_sampler=train_sampler,
                num_workers=cfg["data"]["num_workers"],
                collate_fn=crqa_collate_fn,
                pin_memory=True
            )

        elif sampler_name == "random":

            train_loader = DataLoader(
                train_set,
                batch_size=cfg["data"]["batch_size"],
                shuffle=True,
                num_workers=cfg["data"]["num_workers"],
                collate_fn=crqa_collate_fn,
                pin_memory=True,
            )
        else:
            raise ValueError(f"Unsupported sampler: {sampler_name}. Choose 'balanced' or 'random'.")
    else:

        train_set = CRQADataset(
            csv_path=cfg["data"]["train_csv"],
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

    # val_set = CRQADataset(

    # )
    # val_loader = DataLoader(

    # )

    val_loaders = {}
    if "val_datasets" in cfg["data"]:
        logger.info("[Val] Evaluating each validation dataset independently")
        for val_config in cfg["data"]["val_datasets"]:
            dataset_name = val_config["name"]
            val_set = CRQADataset(
                csv_path=val_config["csv_path"],
                image_size=cfg["data"]["image_size"],
            )
            val_loader = DataLoader(
                val_set,
                batch_size=cfg["data"]["batch_size"],
                shuffle=False,
                num_workers=cfg["data"]["num_workers"],
                collate_fn=crqa_collate_fn,
                pin_memory=True,
            )
            val_loaders[dataset_name] = val_loader
    else:

        logger.info("[Val] Using one validation dataset")
        val_set = CRQADataset(
            csv_path=cfg["data"]["val_csv"],
            image_size=cfg["data"]["image_size"],
        )
        val_loader = DataLoader(
            val_set,
            batch_size=cfg["data"]["batch_size"],
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
            collate_fn=crqa_collate_fn,
            pin_memory=True,
        )
        val_loaders = {"default": val_loader}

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

    trainer = CRQATrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        mae_weight=cfg["train"]["loss"]["mae_weight"],
        rank_weight=cfg["train"]["loss"]["rank_weight"],
        plcc_weight=cfg["train"]["loss"]["plcc_weight"],

    )

    best_avg_srcc = -1.0


    start = 0
    last = os.path.join(output_dir, "last_model.pth")
    if resume and os.path.isfile(last):
        from utils import load_checkpoint
        state = load_checkpoint(last, model, optimizer, map_location=device)
        start = state["epoch"] + 1
        best_avg_srcc = state["metrics"]["best_avg_srcc"]
    for epoch in range(start, cfg["train"]["epochs"]):

        weights = get_loss_weights(epoch, cfg["train"].get("warmup_epochs", 3))
        mae_w = weights["mae"]
        rank_w = weights["rank"]
        plcc_w = weights["plcc"]
        trainer.criterion.mae_w = mae_w
        trainer.criterion.rank_w = rank_w
        trainer.criterion.plcc_w = plcc_w

        train_loss = trainer.train_one_epoch(train_loader, epoch)

        all_metrics = {}
        avg_srcc = 0.0
        total_datasets = len(val_loaders)
        for dataset_name, val_loader in val_loaders.items():
            metrics, _, _ = evaluate(model, val_loader, device)
            all_metrics[dataset_name] = metrics
            avg_srcc += metrics.get("SRCC", 0)

            logger.info(f"Epoch {epoch} [{dataset_name}]: {metrics}")
        avg_srcc /= total_datasets
        logger.info(f"Epoch {epoch}: loss={train_loss:.4f}, avg_SRCC={avg_srcc:.4f}")

        if avg_srcc > best_avg_srcc:
            best_avg_srcc = avg_srcc
            ckpt_path = os.path.join(output_dir, "best_model_avg.pth")
            save_checkpoint(model, optimizer, epoch, {"avg_srcc": avg_srcc, "individual": all_metrics}, ckpt_path)
            logger.info(f"  Best model (avg) saved to {ckpt_path}")



        save_checkpoint(model, optimizer, epoch, {"best_avg_srcc": best_avg_srcc}, last)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/unit_crqa_image.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.config, args.resume)
