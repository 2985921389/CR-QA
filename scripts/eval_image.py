"""Evaluate an image checkpoint and export predicted scores."""

import os
import sys
import argparse
import yaml
import torch
import csv
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import CRQADataset, crqa_collate_fn
from models import CRQAModel
from engine.evaluator import evaluate
from engine.metrics import compute_metrics
from utils import get_logger, set_seed

def load_model_from_config_and_weights(config_path, weights_path, device):

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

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

    checkpoint = torch.load(weights_path, map_location=device)

    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model, cfg

def main(config_path, weights_path, test_csv_path=None):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = get_logger("inference")
    set_seed(42)

    logger.info(f"Starting inference...")
    logger.info(f"Configuration: {config_path}")
    logger.info(f"Weights: {weights_path}")

    model, cfg = load_model_from_config_and_weights(config_path, weights_path, device)

    csv_to_use = test_csv_path or cfg["data"]["test_csv"]

    test_dataset = CRQADataset(
        csv_path=csv_to_use,
        image_size=cfg["data"]["image_size"],
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=crqa_collate_fn,
        pin_memory=True,
    )

    logger.info(f"Test samples: {len(test_dataset)}")

    metrics, predictions, ground_truths = evaluate(model, test_dataloader, device)

    logger.info(f"Inference complete!")
    logger.info(f"Test metrics: {metrics}")

    output_csv = os.path.join(cfg["experiment"]["output_dir"], "inference_results.csv")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Predictions", "Ground_Truth"])
        writer.writerows(zip(predictions, ground_truths))
    logger.info(f"Predictions saved to: {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CR-QA Model Inference Script")
    parser.add_argument("--config", type=str, default="configs/crqa_image_test.yaml",
                        help="Configuration path (YAML)")
    parser.add_argument("--weights", type=str, required=True,
                        help="Checkpoint path (PTH)")  #"outputs/crqa_image/best_model.pth"
    parser.add_argument("--test_csv", type=str, default=None,
                        help="Optional test CSV override")

    args = parser.parse_args()
    main(args.config, args.weights, args.test_csv)
