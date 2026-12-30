"""Encode prompts with a frozen CLIP backbone and a trainable projection."""
import torch
import torch.nn as nn

DEFAULT_CLIP_NAME = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion2b_s34b_b79k"

class PromptEncoder(nn.Module):

    def __init__(
        self,
        out_dim: int = 512,
        clip_name: str = DEFAULT_CLIP_NAME,
        clip_pretrained: str = DEFAULT_CLIP_PRETRAINED,
        freeze_clip: bool = True,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.clip_name = clip_name
        try:
            import open_clip
        except ImportError as e:
            raise ImportError(
                "Install open_clip: pip install open_clip_torch"
            ) from e

        clip_model, _, _ = open_clip.create_model_and_transforms(
            clip_name, pretrained=clip_pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_name)
        self.clip_model = clip_model
        if freeze_clip:
            for p in self.clip_model.parameters():
                p.requires_grad = False
            self.clip_model.eval()

        clip_text_dim = clip_model.text_projection.shape[1] \
            if hasattr(clip_model, "text_projection") else 512
        self.proj = nn.Sequential(
            nn.Linear(clip_text_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
    @torch.no_grad()
    def encode_text_raw(self, prompts):
        device = next(self.parameters()).device

        safe_prompts = [p if (p and len(p) > 0) else "a photo" for p in prompts]
        tokens = self.tokenizer(safe_prompts).to(device)
        feat = self.clip_model.encode_text(tokens)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-8)
        return feat.float()
    def forward(self, prompts):
        """
        prompts: List[str], len=B
        return: [B, out_dim]
        """
        clip_feat = self.encode_text_raw(prompts)  # [B, clip_text_dim]
        return self.proj(clip_feat)                # [B, out_dim]
