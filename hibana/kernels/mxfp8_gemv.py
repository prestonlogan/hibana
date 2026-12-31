"""Native streaming Blackwell sm_121a MXFP8 GEMV, fused clamped_relu2, and sparse column-major GEMV (M = 1..8)."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "mxfp8_gemv.cu"
MAX_ROWS = 8


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_mxfp8_gemv_{rev}", sources=[str(_SRC)],
                extra_cuda_cflags=["-O3"], verbose=False)


def gemv(x: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return module().mxfp8_gemv(x.contiguous(), qweight.view(torch.uint8), scale)


def gemv_relu2(x: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    return module().mxfp8_gemv_relu2(x.contiguous(), qweight.view(torch.uint8), scale, float(clamp_scale))


def sparse_col(x: torch.Tensor, w_col: torch.Tensor, s_col: torch.Tensor) -> torch.Tensor:
    return module().mxfp8_sparse_col(x.contiguous(), w_col, s_col)


def gemv6(x: torch.Tensor, p6: torch.Tensor, p6_exp: torch.Tensor) -> torch.Tensor:
    """Packed-6 dense GEMV for 1 to 12 input rows."""
    return module().mxfp6_gemv(x.contiguous(), p6, p6_exp)


def gemv6_relu2(x: torch.Tensor, p6: torch.Tensor, p6_exp: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Packed-6 dense GEMV with fused clamped ReLU squared for 1 to 12 input rows."""
    return module().mxfp6_gemv_relu2(x.contiguous(), p6, p6_exp, float(clamp_scale))


def sparse_col6(x: torch.Tensor, p6s: torch.Tensor, p6s_exp: torch.Tensor) -> torch.Tensor:
    return module().mxfp6_sparse_col(x.contiguous(), p6s, p6s_exp)
