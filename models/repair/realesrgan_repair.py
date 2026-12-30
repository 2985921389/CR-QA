"""Restore RGB images in chunks and resize each result to its original resolution."""
import os
import torch
import torch.nn.functional as F
from urllib.request import urlretrieve
from .base_repair import BaseRepairModel

REALESRGAN_WEIGHTS = {
    "RealESRGAN_x4plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.1.0/RealESRGAN_x4plus.pth"
    ),
    "RealESRGAN_x2plus": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.1/RealESRGAN_x2plus.pth"
    ),
}
def _download_weights(model_name: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    target = os.path.join(cache_dir, f"{model_name}.pth")
    if not os.path.exists(target):
        url = REALESRGAN_WEIGHTS[model_name]
        print(f"[RealESRGAN] Downloading {model_name} from {url} ...")
        urlretrieve(url, target)
        print(f"[RealESRGAN] Saved to {target}")
    return target
class RealESRGANRepairModel(BaseRepairModel):

    def __init__(
        self,
        model_name: str = "RealESRGAN_x4plus",
        tile: int = 0,
        half: bool = False,
        chunk_size: int = 4,
        cache_dir: str = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.tile = tile
        self.half = half
        self.chunk_size = chunk_size
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/crqa/realesrgan")

        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except ImportError as e:
            raise ImportError(
                "Install Real-ESRGAN dependencies: pip install basicsr realesrgan facexlib"
            ) from e

        if model_name == "RealESRGAN_x4plus":
            arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                           num_block=23, num_grow_ch=32, scale=4)
            self.scale = 4
        elif model_name == "RealESRGAN_x2plus":
            arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                           num_block=23, num_grow_ch=32, scale=2)
            self.scale = 2
        else:
            raise ValueError(f"Unsupported Real-ESRGAN model: {model_name}")

        weight_path = _download_weights(model_name, self.cache_dir)

        self._upsampler = RealESRGANer(
            scale=self.scale,
            model_path=weight_path,
            model=arch,
            tile=tile,
            tile_pad=10,
            pre_pad=0,
            half=half,
            gpu_id=None,
        )

        self.net = self._upsampler.model
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()
    @torch.no_grad()
    def _enhance_one(self, image_chw: torch.Tensor) -> torch.Tensor:

        h, w = image_chw.shape[-2:]
        device = image_chw.device

        x = image_chw.unsqueeze(0)  # [1, 3, H, W]
        if self.half:
            x = x.half()
            self.net = self.net.half()

        y = self.net(x)  # [1, 3, H*scale, W*scale]
        y = y.float().clamp(0.0, 1.0)

        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y.squeeze(0)
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        out_list = []

        for i in range(0, x.shape[0], self.chunk_size):
            chunk = x[i : i + self.chunk_size]
            repaired = torch.stack(
                [self._enhance_one(f) for f in chunk], dim=0
            )
            out_list.append(repaired)
        out = torch.cat(out_list, dim=0)
        return out
