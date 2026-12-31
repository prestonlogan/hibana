"""Fused exact BF16 top-R shortlist + target-head FP32 rescore kernel (`csrc/shortlist_rescore.cu`)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "shortlist_rescore.cu"


@functools.cache
def _module():
    return load_cuda_extension("hibana_shortlist_rescore", _SRC)


def can_shortlist_rescore(
    logits: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    w_scale: torch.Tensor | None,
    row_map: torch.Tensor | None,
    r: int,
) -> bool:
    if not (logits.is_cuda and x.is_cuda and weight.is_cuda):
        return False
    if logits.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return False
    if logits.dim() != 2 or x.dim() != 2 or weight.dim() != 2:
        return False
    if r not in (8, 16, 32) or logits.shape[1] < r:
        return False
    k = x.shape[1]
    if k % 128 != 0 or k > 16384 or weight.shape[1] != k:
        return False
    if logits.stride(1) != 1 or x.stride(1) != 1 or weight.stride(1) != 1:
        return False
    if (x.data_ptr() & 15) != 0 or (x.stride(0) & 7) != 0:
        return False
    if weight.dtype == torch.bfloat16:
        if (weight.data_ptr() & 15) != 0 or (weight.stride(0) & 7) != 0:
            return False
    elif weight.dtype == torch.float8_e4m3fn:
        if (weight.data_ptr() & 3) != 0 or (weight.stride(0) & 3) != 0:
            return False
        if w_scale is not None:
            if not (w_scale.is_cuda and w_scale.dtype == torch.uint8 and w_scale.dim() == 2
                    and w_scale.stride(1) == 1 and w_scale.shape == (weight.shape[0], k // 32)):
                return False
    else:
        return False
    if row_map is not None:
        if not (row_map.is_cuda and row_map.dtype == torch.int64 and row_map.is_contiguous()
                and row_map.numel() >= logits.shape[1]):
            return False
    elif weight.shape[0] < logits.shape[1]:
        return False
    return True


def shortlist_rescore(
    logits: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    w_scale: torch.Tensor | None,
    row_map: torch.Tensor | None,
    r: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(cand [M, r] int64, exact [M, r] fp32)` matching `ShortlistHead._shortlist`."""
    cand, exact = _module().shortlist_rescore(logits, x, weight, w_scale, row_map, int(r))
    return cand, exact
