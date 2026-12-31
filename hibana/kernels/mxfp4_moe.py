"""Native SM121 CUDA distinct-expert MXFP4 MoE kernel (E2M1 + UE8M0/32, clamped_relu2)."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "mxfp4_moe.cu"
_PREFILL_SRC = _SRC.with_name("mxfp4_moe_prefill.cu")
PREFILL_ROWS = 128  # rows per tile in mxfp4_moe_prefill.cu


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_mxfp4_moe_r64_{rev}", sources=[str(_SRC)],
                extra_cuda_cflags=["-O3", "--maxrregcount=64"], verbose=False)


@functools.cache
def prefill_module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_PREFILL_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_mxfp4_moe_prefill_{rev}", sources=[str(_PREFILL_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


def run_small(x, topk_ids, topk_weights, w1, s1, w2, s2, clamp_scale: float = 16.0) -> torch.Tensor:
    return module().mxfp4_moe_small(
        x.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(),
        w1, s1, w2, s2, float(clamp_scale),
    )


def route_512(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, topk: int, scale: float):
    return module().router_topk512(x.contiguous(), w.contiguous(), bias.contiguous(), int(topk), float(scale))


def transpose_w2_col(w2: torch.Tensor, s2: torch.Tensor):
    return module().transpose_w2_col(w2.contiguous(), s2.contiguous())


def run_small_sparse(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
    w1: torch.Tensor, s1: torch.Tensor, w2_col: torch.Tensor, s2_col: torch.Tensor,
    clamp_scale: float = 16.0, *, use_smem: bool = False, use_smem_reduce: bool = False,
) -> torch.Tensor:
    return module().mxfp4_moe_small_sparse(
        x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
        w1, s1, w2_col, s2_col, float(clamp_scale), use_smem, use_smem_reduce,
    )


def topk_512(biased: torch.Tensor, raw_sig: torch.Tensor, topk: int, scale: float):
    return module().topk_512(biased, raw_sig, int(topk), float(scale))
