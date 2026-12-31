"""NF11: 100% bit-exact lossless ~11.2-bit BF16 weight compression and SM121 decode GEMV/TC-GEMM."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "nf11.cu"
CHUNK = 256
MAX_M = 16


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_nf11_{rev}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


@dataclass
class Nf11:
    packed: torch.Tensor   # uint8 [N, n_segs * 1408]
    esc: torch.Tensor      # uint8 [total_esc]
    seg_esc: torch.Tensor  # int32 [N * n_segs]
    in_features: int
    e_base: int

    @property
    def out_features(self) -> int:
        return self.packed.shape[0]

    @property
    def bytes(self) -> int:
        return self.packed.numel() + self.esc.numel() + self.seg_esc.numel() * 4


def pack(weight: torch.Tensor) -> Nf11:
    n, k = weight.shape
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or k % CHUNK != 0:
        raise ValueError("NF11 requires CUDA BF16 [N, K] with K % 256 == 0")
    exp = ((weight.view(torch.int16).to(torch.int32) & 0xFFFF) >> 7) & 0xFF
    cnt = torch.bincount(exp.reshape(-1), minlength=256).cpu()
    best_eb = max(range(1, 248), key=lambda eb: int(cnt[eb:eb + 7].sum()))
    packed, esc, seg_esc = module().nf11_pack(weight.contiguous(), best_eb)
    return Nf11(packed, esc, seg_esc, k, best_eb)


def gemv(x: torch.Tensor, nf11: Nf11) -> torch.Tensor:
    return module().nf11_gemv(x.contiguous(), nf11.packed, nf11.esc, nf11.seg_esc, nf11.in_features, nf11.e_base)


def route_down(x: torch.Tensor, nf_fused: Nf11, bias: torch.Tensor, n_route: int = 512):
    """Fused NF11 router and down projection for 1 to 12 input rows."""
    return module().nf11_route512_down(x.contiguous(), nf_fused.packed, nf_fused.esc, nf_fused.seg_esc, bias.contiguous(), int(n_route), nf_fused.in_features, nf_fused.e_base)
