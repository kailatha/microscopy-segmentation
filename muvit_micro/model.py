"""MuViT segmentation model (MuViT-seg, Sec. 3.4 of the paper).

encoder : MuViTEncoder2d from the official `muvit` package (ViT, 12 layers, patch 8,
          world-coordinate RoPE across resolution levels). It can be initialised from a
          multi-resolution MAE checkpoint (pretrain_mae.py).
heads   : "unetr" - the paper's UNETR-style decoder: skip connections from encoder
                    layers [0, 5, 11] -> three decoder stages, upsampling to full
                    resolution. Prediction only at the finest level (l = 1).
          "vit"   - a pure transformer head: MuViTDecoder2d (cross-attention from the
                    level-1 tokens to the tokens of all levels, with RoPE) followed by a
                    linear patch-to-pixel projection. No convolutions at all.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .compat import MuViTDecoder2d, MuViTEncoder2d, MuViTMAE2d


def _conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


class UNETRHead(nn.Module):
    """UNETR-like decoder for a patch-8 ViT with three skip stages."""

    def __init__(self, dim: int, in_channels: int, num_classes: int, patch_size: int, n_skips: int = 3, ch: Sequence[int] = (256, 128, 64)):
        super().__init__()
        if patch_size != 2 ** n_skips:
            raise ValueError(f"UNETR head with {n_skips} stages needs patch_size={2 ** n_skips}")
        self.n_skips = n_skips
        # bottleneck from the deepest skip (h = H/P)
        self.bottleneck = _conv_block(dim, ch[0])
        # skips from shallower layers, upsampled by deconvs to their stage resolution
        self.skip_proj = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        c_prev = ch[0]
        for s in range(1, n_skips):
            n_up = s  # stage s works at resolution (H/P) * 2**s
            layers = []
            for _ in range(n_up):
                layers += [nn.ConvTranspose2d(dim if not layers else ch[s], ch[s], 2, stride=2), nn.GELU()]
            self.skip_proj.append(nn.Sequential(*layers))
            self.ups.append(nn.ConvTranspose2d(c_prev, ch[s], 2, stride=2))
            self.blocks.append(_conv_block(2 * ch[s], ch[s]))
            c_prev = ch[s]
        # last upsampling to full resolution + raw image skip (standard UNETR)
        c_last = max(ch[-1] // 2, 32)
        self.up_final = nn.ConvTranspose2d(c_prev, c_last, 2, stride=2)
        self.img_skip = _conv_block(in_channels, c_last)
        self.block_final = _conv_block(2 * c_last, c_last)
        self.out = nn.Conv2d(c_last, num_classes, 1)

    def forward(self, skips: Sequence[torch.Tensor], img: torch.Tensor) -> torch.Tensor:
        """skips: list (shallow -> deep) of (B, D, h, w); img: (B, C, H, W) finest level."""
        x = self.bottleneck(skips[-1])
        for s in range(1, self.n_skips):
            x = self.ups[s - 1](x)
            sk = self.skip_proj[s - 1](skips[self.n_skips - 1 - s])
            x = self.blocks[s - 1](torch.cat([x, sk], 1))
        x = self.up_final(x)
        x = self.block_final(torch.cat([x, self.img_skip(img)], 1))
        return self.out(x)


class ViTHead(nn.Module):
    """Pure transformer head: MuViT decoder layers + linear projection to pixels."""

    def __init__(self, in_dim: int, num_classes: int, patch_size: int, dim: int = 256, num_layers: int = 2, heads: int = 4):
        super().__init__()
        self.decoder = MuViTDecoder2d(in_channels=in_dim, dim=dim, num_layers=num_layers, heads=heads)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, patch_size * patch_size * num_classes)
        self.P = patch_size
        self.K = num_classes

    def forward(self, q, q_coords, ctx, ctx_coords, h, w):
        y = self.decoder(q, coords=q_coords, context=ctx, context_coords=ctx_coords)
        y = self.proj(self.norm(y))
        return rearrange(y, "b (h w) (p1 p2 k) -> b k (h p1) (w p2)", h=h, w=w, p1=self.P, p2=self.P, k=self.K)


class MuViTSeg(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        levels: Sequence[int] = (1, 4, 8),
        num_classes: int = 2,
        patch_size: int = 8,
        dim: int = 384,
        heads: int = 6,
        num_layers: int = 12,
        head: str = "unetr",
        skip_layers: Optional[Sequence[int]] = None,
        dropout: float = 0.0,
        naive_bbox: bool = False,
        encoder: Optional[MuViTEncoder2d] = None,
    ):
        super().__init__()
        if encoder is None:
            encoder = MuViTEncoder2d(
                in_channels=in_channels, levels=tuple(levels), patch_size=patch_size,
                num_layers=num_layers, dim=dim, heads=heads, dropout=dropout,
            )
        self.encoder = encoder
        dim = encoder.dim
        patch_size = encoder.patch_size[0]
        num_layers = len(encoder.layers)
        levels = tuple(encoder.levels)
        if skip_layers is None:  # paper: [0, 5, 11] for a 12-layer encoder
            skip_layers = (0, num_layers // 2 - 1, num_layers - 1)
        self.skip_layers = tuple(skip_layers)
        self.naive_bbox = naive_bbox
        self.head_type = head
        self.P = patch_size
        self.levels = levels
        self.config = dict(
            in_channels=in_channels, levels=list(levels), num_classes=num_classes,
            patch_size=patch_size, dim=dim, heads=encoder._config["heads"],
            num_layers=num_layers, head=head, skip_layers=list(self.skip_layers),
            dropout=dropout, naive_bbox=naive_bbox,
        )
        if head == "unetr":
            self.head = UNETRHead(dim, in_channels, num_classes, patch_size, n_skips=len(self.skip_layers))
        elif head == "vit":
            self.head = ViTHead(dim * len(self.skip_layers), num_classes, patch_size)
        else:
            raise ValueError("head must be 'unetr' or 'vit'")

    @classmethod
    def from_mae(cls, mae_folder: str, levels: Optional[Sequence[int]] = None, **kw):
        """Build a segmentation model whose encoder is taken from a MuViT MAE checkpoint."""
        mae = MuViTMAE2d.from_folder(mae_folder)
        enc = mae.encoder
        if levels is not None and tuple(levels) != tuple(enc.levels):
            enc = enc.extract_levels(tuple(levels))
        c = enc._config
        return cls(in_channels=c["in_channels"], levels=tuple(enc.levels), encoder=enc, **kw)

    def forward(self, x: torch.Tensor, bbox: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x (B, L, C, S, S), bbox (B, L, 2, 2) -> logits (B, K, S, S) for level 1."""
        B, L, C, H, W = x.shape
        h, w = H // self.P, W // self.P
        N = h * w
        if self.naive_bbox:
            bbox = None  # ablation of the paper: centred, location-agnostic boxes
        _, coords, _, inter = self.encoder(x, bbox=bbox, return_intermediate_idxs=self.skip_layers)
        if self.head_type == "unetr":
            skips = [rearrange(t[:, :N], "b (h w) d -> b d h w", h=h, w=w) for t in inter]
            return self.head(skips, x[:, 0])
        feats = torch.cat(inter, -1)
        return self.head(feats[:, :N], coords[:, :N], feats, coords, h, w)


def build_model(config: dict) -> MuViTSeg:
    cfg = dict(config)
    cfg["levels"] = tuple(cfg["levels"])
    cfg["skip_layers"] = tuple(cfg["skip_layers"]) if cfg.get("skip_layers") else None
    return MuViTSeg(**cfg)


def load_checkpoint(path: str, device="cpu") -> MuViTSeg:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()
