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


def _packB_bytes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack uint8 codes [N, K] into `bits`-bit stream bytes [N, K*bits/8] (8 codes per `bits` bytes)."""
    n, k = codes.shape
    c = codes.view(n, k // 8, 8).to(torch.int64)
    acc = torch.zeros_like(c[..., 0])
    for i in range(8):
        acc = acc | (c[..., i] << (bits * i))
    b = acc.view(torch.uint8).view(n, k // 8, 8)
    return b[..., :bits].reshape(n, k * bits // 8).contiguous()


def _pack7_bytes(codes: torch.Tensor) -> torch.Tensor:
    """Bit-pack uint8 codes (<=127) [N, K] into 7-bit stream bytes [N, K*7/8] (8 codes per 7 bytes)."""
    return _packB_bytes(codes, 7)


@dataclass
class Q8G32Asym:
    q: torch.Tensor               # uint8 [N_main, K]
    sz: torch.Tensor              # float16 [N_main, K // 32, 2]
    w_tail: torch.Tensor | None   # bfloat16 [N_tail, K] or None
    in_features: int
    p7: torch.Tensor | None = None    # packed-7 bytes [N_main, K*7/8] (Trial 206, env-gated)
    sz7: torch.Tensor | None = None   # float16 [N_main, K // 32, 2] for p7 codes
    p6: torch.Tensor | None = None    # packed-6 bytes [N_main, K*6/8] (Trial 209, env-gated, takes precedence over p7)
    sz6: torch.Tensor | None = None
    mp6: torch.Tensor | None = None   # Trial 236 mixed: packed-6 bytes for the top-60% sensitivity rows
    msz6: torch.Tensor | None = None
    mp5: torch.Tensor | None = None   # Trial 236 mixed: packed-5 bytes for the bottom-40% rows
    msz5: torch.Tensor | None = None
    perm: torch.Tensor | None = None  # Trial 236 mixed: computed-row -> original row index map
    p6g64: torch.Tensor | None = None  # Trial 243: packed-6 bytes with group-64 scales
    sz6g64: torch.Tensor | None = None

    @property
    def out_features(self) -> int:
        return self.q.shape[0] + (self.w_tail.shape[0] if self.w_tail is not None else 0)

    @property
    def bytes(self) -> int:
        b = self.q.numel() + self.sz.numel() * 2 + (self.w_tail.numel() * 2 if self.w_tail is not None else 0)
        if self.p7 is not None:
            b += self.p7.numel() + self.sz7.numel() * 2
        if self.p6 is not None:
            b += self.p6.numel() + self.sz6.numel() * 2
        if self.mp6 is not None:
            b += self.mp6.numel() + self.msz6.numel() * 2 + self.mp5.numel() + self.msz5.numel() * 2
        if self.p6g64 is not None:
            b += self.p6g64.numel() + self.sz6g64.numel() * 2
        return b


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
    obj = Q8G32Asym(q, sz, w_tail, k)
    if os.environ.get("HIBANA_NEMOCHONK_Q8_6BIT", "0") == "1":
        codes6, sz6 = module().pack_q8g32_asym6(w_main)
        obj.p6 = _packB_bytes(codes6, 6)
        obj.sz6 = sz6
    elif os.environ.get("HIBANA_NEMOCHONK_Q8_7BIT", "0") == "1":
        codes7, sz7 = module().pack_q8g32_asym7(w_main)
        obj.p7 = _pack7_bytes(codes7)
        obj.sz7 = sz7
    return obj


def gemv(x: torch.Tensor, q8: Q8G32Asym) -> torch.Tensor:
    xc = x.contiguous()
    if q8.p6g64 is not None and 1 <= xc.shape[0] <= 8:
        # Trial 243 group-64 packed-6: scales stored once per 64 weights; tail via F.linear.
        main = module().q8g32_packed6_g64_gemv(xc, q8.p6g64, q8.sz6g64)
        if q8.w_tail is not None:
            return torch.cat([main, torch.nn.functional.linear(xc, q8.w_tail)], dim=1)
        return main
    if q8.mp6 is not None and 1 <= xc.shape[0] <= 4:
        # Trial 237 mixed-level single launch: packed-6 rows + packed-5 rows in permuted order,
        # unpermuted here; tail via F.linear. (M=5..8 falls through to packed-6 full storage.)
        main = module().q8g32_mixed_gemv(xc, q8.mp6, q8.msz6, q8.mp5, q8.msz5, int(q8.mp6.shape[0]))
        out = torch.empty((xc.shape[0], main.shape[1]), dtype=xc.dtype, device=xc.device)
        out.index_copy_(1, q8.perm, main)
        if q8.w_tail is not None:
            return torch.cat([out, torch.nn.functional.linear(xc, q8.w_tail)], dim=1)
        return out
    if q8.p6 is not None and 1 <= xc.shape[0] <= 8:
        if q8.w_tail is not None:
            return module().q8g32_packed6_gemv_with_bf16_tail(xc, q8.p6, q8.sz6, q8.w_tail)
        return module().q8g32_packed6_gemv(xc, q8.p6, q8.sz6)
    if q8.p7 is not None and 1 <= xc.shape[0] <= 4:
        if q8.w_tail is not None:
            return module().q8g32_packed7_gemv_with_bf16_tail(xc, q8.p7, q8.sz7, q8.w_tail)
        return module().q8g32_packed7_gemv(xc, q8.p7, q8.sz7)
    if q8.w_tail is not None:
        return module().q8g32_asym_gemv_with_bf16_tail(xc, q8.q, q8.sz, q8.w_tail)
    return module().q8g32_asym_gemv(xc, q8.q, q8.sz)
