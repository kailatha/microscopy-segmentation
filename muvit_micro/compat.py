"""Compatibility helpers for the `muvit` package.

The official `muvit` code uses `@classmethod @property`, which no longer works on
Python >= 3.13 (the property is returned instead of its value). On Kaggle (3.11) and
Colab (3.12) everything works out of the box; on 3.13 we patch the 2D classes by
replacing those descriptors with plain class attributes. Import this module before
creating any MuViT object (the other modules of this package already do it).
"""
import sys

from muvit import decoders as _dec
from muvit import encoders as _enc
from muvit import mae as _mae

_PATCHED = False


def patch_muvit() -> None:
    global _PATCHED
    if _PATCHED:
        return
    if sys.version_info >= (3, 13):
        for cls in (_enc.MuViTEncoder2d, _dec.MuViTDecoder2d, _mae.MuViTMAE2d):
            cls.ndim = 2
        _mae.MuViTMAE2d.encoder_class = _enc.MuViTEncoder2d
        _mae.MuViTMAE2d.decoder_class = _dec.MuViTDecoder2d
    _PATCHED = True


patch_muvit()

MuViTEncoder2d = _enc.MuViTEncoder2d
MuViTDecoder2d = _dec.MuViTDecoder2d
MuViTMAE2d = _mae.MuViTMAE2d
