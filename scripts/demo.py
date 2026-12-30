"""Run an image quality smoke test."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from models import CRQAModel
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = CRQAModel(
        repair_type="dummy",
        spatial_backbone="convnext_tiny",
        fusion_dim=256,
        num_fusion_layers=2,
        num_heads=4,
        dropout=0.1,
        use_text=False,
        pretrained=False,
    ).to(device).eval()

    images = torch.rand(2, 3, 224, 224, device=device)
    prompts = ["a cat playing piano", "a dog running on the beach"]
    with torch.no_grad():
        out = model(images, prompts)
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            print(f"{k:18s}: shape={tuple(v.shape)}")
        else:
            print(f"{k:18s}: {v}")
    print("\nDemo passed. CR-QA pipeline works end-to-end.")
if __name__ == "__main__":
    main()
