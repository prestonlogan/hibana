"""SM120/121 CUDA kernels for Flash-Next small BF16 projections, 1-block route_budget, and PDL inject_combine_norm."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "flashnext_fast.cu"


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_flashnext_fast_{rev}", sources=[str(_SRC)],
                extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


def bf16_small_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return module().bf16_small_gemm(x.contiguous(), w.contiguous())


def route_budget_256(logits: torch.Tensor, k: int, keep: int, budget: int, slots: torch.Tensor | None = None,
                     steps: int = 1, repeat: bool = False, per_request: int = 0, min_cap: int = 0):
    return tuple(module().route_budget_256(logits.contiguous(), int(k), int(keep), int(budget), slots,
                                           int(steps), bool(repeat), int(per_request), int(min_cap)))


def inject_combine_norm_cuda(hyper: torch.Tensor, block: torch.Tensor, inj, hc: int, hidden: int,
                             weight: torch.Tensor, eps: float):
    if isinstance(inj, tuple):
        x, wi = inj
        return tuple(module().inject_combine_norm_cuda(hyper.contiguous(), block.contiguous(), None,
                                                       x.contiguous(), wi.contiguous(), weight.contiguous(),
                                                       int(hc), int(hidden), float(eps)))
    return tuple(module().inject_combine_norm_cuda(hyper.contiguous(), block.contiguous(), inj.contiguous(),
                                                   None, None, weight.contiguous(), int(hc), int(hidden), float(eps)))


def moe_combine_pairs_2048(y: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, shared: torch.Tensor,
                           x: torch.Tensor, gate_w: torch.Tensor, e_lo: int, e_n: int) -> torch.Tensor:
    return module().moe_combine_pairs_2048(y.contiguous(), ids.contiguous(), weights.contiguous(),
                                           shared.contiguous(), x.contiguous(), gate_w.contiguous(),
                                           int(e_lo), int(e_n))


def silu_mul_cuda(gu: torch.Tensor) -> torch.Tensor:
    return module().silu_mul_cuda(gu.contiguous())
