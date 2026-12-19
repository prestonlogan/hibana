"""Q8G32_asym: asymmetric group-32 UINT8 + half2(scale, zp) decode GEMV/TC-GEMM with optional exact BF16 tail."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "q8g32_asym.cu"
GROUP = 32
MAX_M = 16


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_q8g32_asym_{rev}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


@dataclass
class Q8G32Asym:
    q: torch.Tensor               # uint8 [N_main, K]
    sz: torch.Tensor              # float16 [N_main, K // 32, 2]
    w_tail: torch.Tensor | None   # bfloat16 [N_tail, K] or None
    in_features: int

    @property
    def out_features(self) -> int:
        return self.q.shape[0] + (self.w_tail.shape[0] if self.w_tail is not None else 0)

    @property
    def bytes(self) -> int:
        return self.q.numel() + self.sz.numel() * 2 + (self.w_tail.numel() * 2 if self.w_tail is not None else 0)


def pack(weight: torch.Tensor, tail_rows: int = 0) -> Q8G32Asym:
    n, k = weight.shape
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or k % GROUP != 0:
        raise ValueError("Q8G32Asym requires CUDA BF16 [N, K] with K % 32 == 0")
    if tail_rows > 0:
        w_main = weight[:n - tail_rows].contiguous()
        w_tail = weight[n - tail_rows:].contiguous()
    else:
        w_main = weight.contiguous()
        w_tail = None
    q, sz = module().pack_q8g32_asym(w_main)
    return Q8G32Asym(q, sz, w_tail, k)


def gemv(x: torch.Tensor, q8: Q8G32Asym) -> torch.Tensor:
    xc = x.contiguous()
    if q8.w_tail is not None:
        return module().q8g32_asym_gemv_with_bf16_tail(xc, q8.q, q8.sz, q8.w_tail)
    return module().q8g32_asym_gemv(xc, q8.q, q8.sz)
