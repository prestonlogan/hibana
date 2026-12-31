"""Lossless 11.2-bit BF16 (csrc/nf11.cu): sign, mantissa and an exponent offset, with escapes for the rare exponents."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load

CHUNK = 256
SEGMENT = 1024  # the input widths the products take are multiples of this
MAX_ROWS = 16
ROUTE_ROWS = 12


@cache
def module():
    return load("nf11")


@dataclass
class Nf11:
    packed: torch.Tensor  # uint8 [N, segments * 1408]
    escapes: torch.Tensor  # uint8 [total escapes]
    segment_escapes: torch.Tensor  # int32 [N * segments]
    in_features: int
    exponent_base: int

    @property
    def out_features(self) -> int:
        return self.packed.shape[0]

    @property
    def bytes(self) -> int:
        return self.packed.numel() + self.escapes.numel() + self.segment_escapes.numel() * 4


def pack(weight: torch.Tensor) -> Nf11:
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or weight.shape[1] % SEGMENT:
        raise ValueError(f"NF11 packs CUDA BF16 [N, K] with K a multiple of {SEGMENT}")
    exponents = ((weight.view(torch.int16).to(torch.int32) & 0xFFFF) >> 7) & 0xFF
    counts = torch.bincount(exponents.reshape(-1), minlength=256).cpu()
    base = max(range(1, 248), key=lambda e: int(counts[e:e + 7].sum()))
    return Nf11(*module().nf11_pack(weight.contiguous(), base), weight.shape[1], base)


def gemv(x: torch.Tensor, w: Nf11) -> torch.Tensor:
    return module().nf11_gemv(x.contiguous(), w.packed, w.escapes, w.segment_escapes, w.in_features, w.exponent_base)


def route_down(x: torch.Tensor, w: Nf11, bias: torch.Tensor):
    """The router and the experts' down projection, packed as one matrix (the 512 router rows first), in one launch
    of up to ROUTE_ROWS rows: (biased scores, scores, latent)."""
    return module().nf11_route512_down(x.contiguous(), w.packed, w.escapes, w.segment_escapes, bias.contiguous(), 512,
                                       w.in_features, w.exponent_base)
