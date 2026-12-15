"""CUDA small-M FP8 GEMV (see csrc/fp8_gemv.cu), compiled on first use.

The build is cached by torch under $HOME/.cache/torch_extensions, so it persists across restarts.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "fp8_gemv.cu"
_FAST_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    arch = current().cuda_arch
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)
    # One build per source revision (as kernels/w3.py): checkouts of different revisions share the build cache.
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(
        name=f"hibana_fp8_gemv_{revision}",
        sources=[str(_SRC)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


def fp8_gemv_cuda(x_q: torch.Tensor, w_q: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """x_q: [M<=4, K] fp8, w_q: [N, K] fp8, alpha: [] or [1] fp32 -> [M, N] bf16."""
    return _module().fp8_gemv(x_q.contiguous(), w_q, alpha.reshape(1).contiguous())


def fp8_gemv_quant_cuda(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, scale_out: torch.Tensor | None = None) -> torch.Tensor:
    """x: BF16 [M<=4, K], quantized per tensor inside the GEMV exactly as `flashnext_fused.quant_fp8_small` quantizes
    it (one launch instead of two, the same bits); w_q: [N, K] fp8 with its [1, 1] fp32 scale -> [M, N] bf16.
    `scale_out` ([1] fp32) receives the activation scale when given."""
    return _module().fp8_gemv_quant(x.contiguous(), w_q, w_scale.reshape(1).contiguous(), scale_out)


def fp8_gemv_quant_rowwise_cuda(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """x: BF16 [M<=4, K], quantized independently a row; w_q: [N, K] fp8 with w_scale [N, 1] fp32 -> [M, N] bf16."""
    return _module().fp8_gemv_quant_rowwise(x.contiguous(), w_q, w_scale.reshape(-1).contiguous())


def _fast_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    found = _FAST_SCRATCH.get(index)
    if found is None:
        xq = torch.empty((4, 8192), dtype=torch.uint8, device=device)
        xs = torch.empty((4,), dtype=torch.float32, device=device)
        found = (xq, xs)
        _FAST_SCRATCH[index] = found
    return found


def prewarm_fast_gemv(device: torch.device) -> None:
    if os.environ.get("HIBANA_FP8_GEMV_FAST", "0") == "1":
        _fast_scratch(device)


def fp8_gemv_quant_rowwise_fast_cuda(x: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Bit preserving activation quantization plus split-K rowwise FP8 GEMV."""
    xq, xs = _fast_scratch(x.device)
    if "HIBANA_FP8_GEMV_FAST_CHUNKS" in os.environ:
        chunks = int(os.environ["HIBANA_FP8_GEMV_FAST_CHUNKS"])
    elif x.shape[0] == 1:
        chunks = 4 if x.shape[1] == 2048 and w_q.shape[0] >= 12288 else 3
    else:
        chunks = 8 if x.shape[1] >= 4096 else 4
    per_block = int(os.environ.get("HIBANA_FP8_GEMV_FAST_PER_BLOCK", "2"))
    return _module().fp8_gemv_quant_rowwise_fast(x.contiguous(), w_q, w_scale.reshape(-1).contiguous(), xq, xs, chunks, per_block)
