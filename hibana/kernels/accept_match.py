"""Fused CUDA kernel for speculative decoding relaxed-acceptance matching (`csrc/accept_match.cu`)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "accept_match.cu"


@functools.cache
def _module():
    # Exact IEEE comparison without --use_fast_math so subnormal logits are never flushed to zero.
    return load_cuda_extension("hibana_accept_match", _SRC, extra_cuda_cflags=["-O3"])


def relaxed_accept_match(
    y: torch.Tensor,
    z: torch.Tensor,
    logits: torch.Tensor,
    relax: torch.Tensor,
) -> torch.Tensor:
    """Fused exact-or-relaxed token match `[b, k]` bool, bit-identical to PyTorch `accept_block`.

    Precondition: `z[:, :k]` holds `logits.argmax(dim=-1)` so `logits[r, j, z[r, j]]` equals `logits[r, j].max()`.
    """
    return _module().relaxed_accept_match(y, z, logits, relax)
