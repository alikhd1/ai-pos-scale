"""
dino_engine.py
--------------
DINOv2 ViT-S/14 in plain PyTorch, used to name the pastry that was just added.

Why DINOv2 and not MobileNetV2: on 1237 real labelled sales from the pastry
counter (30 Nov - 13 Dec 2026), each day judged only against the days before it,
DINOv2-S with a linear classifier named the product first 77% of the time and
within three 88% (products with at least 5 earlier samples); MobileNetV2 with
the same classifier 68% / 82%; CLIP ViT-B/32 and EfficientNet-B0 were no better
than MobileNetV2.  The price is speed: ~120-210 ms a picture on an i5-4570
against ~40 ms.

The network is written out here (parameter names identical to the official
checkpoint) so neither torch.hub nor the DINOv2 repository is needed on the
till; tests/test_dino_engine.py checks it against the official model.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Callable, List, Optional, Sequence

import numpy as np

try:
    import cv2
except Exception:                       # pragma: no cover
    cv2 = None

log = logging.getLogger("dino")

BACKBONE_ID = "dinov2_vits14"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
WEIGHTS_FILE = "dinov2_vits14_pretrain.pth"
EMBEDDING_DIM = 384
INPUT_SIZE = 224
PATCH = 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def ensure_weights(dest: str = "", progress: Optional[Callable[[str], None]] = None) -> str:
    """The checkpoint at ``dest``, else in the torch hub cache, else downloaded (84 MB)."""
    if dest and os.path.isfile(dest):
        return dest
    import torch
    cached = os.path.join(torch.hub.get_dir(), "checkpoints", WEIGHTS_FILE)
    if os.path.isfile(cached):
        if not dest:
            return cached
        # copy it so build.bat can bundle it next to the app
        import shutil
        os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
        shutil.copyfile(cached, dest)
        return dest
    target = dest or cached
    os.makedirs(os.path.dirname(os.path.abspath(target)) or ".", exist_ok=True)
    if progress:
        progress(f"downloading {WEIGHTS_URL}")
    log.info("downloading DINOv2 weights to %s", target)
    torch.hub.download_url_to_file(WEIGHTS_URL, target, progress=False)
    return target


def build_vit_s14():
    """An ``nn.Module`` whose state dict matches ``dinov2_vits14_pretrain.pth``."""
    import torch
    from torch import nn
    F = nn.functional
    dim, depth, heads = 384, 12, 6

    class LayerScale(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x * self.gamma

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(dim, dim * 3)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            q, k, v = self.qkv(x).reshape(B, N, 3, heads, C // heads).unbind(2)
            x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return self.proj(x.transpose(1, 2).reshape(B, N, C))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim * 4)
            self.fc2 = nn.Linear(dim * 4, dim)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-6)
            self.attn = Attention()
            self.ls1 = LayerScale()
            self.norm2 = nn.LayerNorm(dim, eps=1e-6)
            self.mlp = Mlp()
            self.ls2 = LayerScale()

        def forward(self, x):
            x = x + self.ls1(self.attn(self.norm1(x)))
            return x + self.ls2(self.mlp(self.norm2(x)))

    class PatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv2d(3, dim, PATCH, PATCH)

        def forward(self, x):
            return self.proj(x).flatten(2).transpose(1, 2)

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = PatchEmbed()
            n = (518 // PATCH) ** 2                            # the checkpoint was trained at 518x518
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
            self.mask_token = nn.Parameter(torch.zeros(1, dim))  # unused, kept so the state dict loads strictly
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            self.norm = nn.LayerNorm(dim, eps=1e-6)
            self._pos = None

        def pos_for(self, w0: int, h0: int):
            """Position embedding resized to a w0 x h0 grid, exactly as DINOv2 does it."""
            if self._pos is not None and self._pos[0] == (w0, h0):
                return self._pos[1]
            pe = self.pos_embed.float()
            N = pe.shape[1] - 1
            M = int(math.sqrt(N))
            if (w0, h0) == (M, M):
                out = pe
            else:
                patch = F.interpolate(pe[:, 1:].reshape(1, M, M, dim).permute(0, 3, 1, 2), mode="bicubic",
                                      antialias=False, scale_factor=((w0 + 0.1) / M, (h0 + 0.1) / M))
                out = torch.cat((pe[:, :1], patch.permute(0, 2, 3, 1).reshape(1, -1, dim)), 1)
            self._pos = ((w0, h0), out.detach())
            return self._pos[1]

        def forward(self, x):
            h, w = x.shape[-2:]
            x = self.patch_embed(x)
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), 1)
            x = x + self.pos_for(w // PATCH, h // PATCH)
            for blk in self.blocks:
                x = blk(x)
            return self.norm(x)[:, 0]                          # the normalised class token

    return ViT()


class DinoExtractor:
    """Normalised 384-d DINOv2 embeddings of BGR pictures, on the CPU."""

    backbone_id = BACKBONE_ID
    dim = EMBEDDING_DIM

    def __init__(self, weights: str = "", num_threads: int = 1, progress: Optional[Callable[[str], None]] = None):
        import torch
        self.torch = torch
        try:
            torch.set_num_threads(max(1, int(num_threads)))
        except Exception:  # pragma: no cover
            pass
        if progress:
            progress("loading DINOv2")
        model = build_vit_s14()
        path = ensure_weights(weights, progress)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.model = model.eval()
        self.weights_path = path
        self.embed_batch([np.zeros((INPUT_SIZE, INPUT_SIZE, 3), np.uint8)])   # warm-up
        log.info("DINOv2-S ready (weights: %s)", path)

    @staticmethod
    def preprocess(bgr: np.ndarray) -> np.ndarray:
        """Pad to a square with black (no distortion), resize to 224, ImageNet-normalise."""
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        s = max(h, w)
        sq = np.zeros((s, s, 3), np.uint8)
        sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = bgr
        rgb = cv2.cvtColor(cv2.resize(sq, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)

    def embed_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        if len(images) == 0:
            return np.zeros((0, EMBEDDING_DIM), np.float32)
        torch = self.torch
        with torch.inference_mode():
            v = self.model(torch.from_numpy(np.ascontiguousarray(np.stack([self.preprocess(i) for i in images]))))
            return torch.nn.functional.normalize(v, dim=1).numpy().astype(np.float32)

    def embed(self, image: np.ndarray) -> np.ndarray:
        return self.embed_batch([image])[0]
