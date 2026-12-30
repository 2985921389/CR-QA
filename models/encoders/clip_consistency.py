"""Project original and restored image-text cosine similarities and their difference into one token."""

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)
class CLIPConsistencyBranch(nn.Module):

    def __init__(
        self,
        out_dim: int = 512,
        clip_name: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
        shared_text_encoder=None,
    ):
        super().__init__()
        self.out_dim = out_dim
        if shared_text_encoder is not None:

            self.clip_model = shared_text_encoder.clip_model
            self.tokenizer  = shared_text_encoder.tokenizer
        else:
            import open_clip
            clip_model, _, _ = open_clip.create_model_and_transforms(
                clip_name, pretrained=clip_pretrained
            )
            self.clip_model = clip_model
            self.tokenizer  = open_clip.get_tokenizer(clip_name)
            for p in self.clip_model.parameters():
                p.requires_grad = False
            self.clip_model.eval()

        self.register_buffer(
            "clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "clip_std",  torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False
        )

        self.consistency_proj = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
            nn.LayerNorm(out_dim),
        )
    def _normalize_for_clip(self, x: torch.Tensor) -> torch.Tensor:

        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear",
                              align_corners=False)
        return (x - self.clip_mean) / self.clip_std
    @torch.no_grad()
    def _encode_image(self, images):
        features = self.clip_model.encode_image(self._normalize_for_clip(images))
        return F.normalize(features.float(), dim=-1)

    @torch.no_grad()
    def _encode_text(self, prompts) -> torch.Tensor:
        device = self.clip_mean.device
        safe = [p if (p and len(p) > 0) else "a photo" for p in prompts]
        tokens = self.tokenizer(safe).to(device)
        feat = self.clip_model.encode_text(tokens)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-8)
        return feat.float()
    def forward(self, images_orig, images_repair, prompts):

        img_orig   = self._encode_image(images_orig)     # [B, D]
        img_repair = self._encode_image(images_repair)   # [B, D]
        txt        = self._encode_text(prompts)          # [B, D]

        # Unit-length features turn dot products into cosine similarities.
        sim_orig   = (img_orig   * txt).sum(dim=-1)  # [B]
        sim_repair = (img_repair * txt).sum(dim=-1)  # [B]
        delta_sim  = sim_repair - sim_orig           # [B]
        cons_vec = torch.stack([sim_orig, sim_repair, delta_sim], dim=-1)  # [B, 3]
        token = self.consistency_proj(cons_vec).unsqueeze(1)               # [B, 1, D]
        extras = {
            "sim_orig":   sim_orig.detach(),
            "sim_repair": sim_repair.detach(),
            "delta_sim":  delta_sim.detach(),
        }
        return token, extras
