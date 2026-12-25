"""Python loader & wrapper for the single-pass SM121 PTX sparse MLA prefill kernel."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from hibana.v1.models.glm54.target.kernels.native import abi_tag, sm120_arch, sources

_CSRC = Path(__file__).parent / "csrc" / "mla_prefill_sm121.cu"


@lru_cache(maxsize=2)
def _module(arch: int | None = None):
    arch = sm120_arch() if arch is None else arch
    rev = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:16]
    return load(
        name=f"glm54_mla_prefill_sm{arch}a_{abi_tag()}_{rev}",
        sources=sources([_CSRC]),
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch}a,code=sm_{arch}a", "--use_fast_math"],
        verbose=False,
    )


def prefill_mla_ptx(
    q: torch.Tensor,
    prefix: torch.Tensor,
    current: torch.Tensor | None,
    indices: torch.Tensor,
    start: int,
):
    """Single-pass SM121 PTX sparse MLA prefill (supports both int16 compact and int32 indices)."""
    cur = current.contiguous() if current is not None else None
    return _module(sm120_arch(q.device)).mla_prefill_sm121(
        q.contiguous(), prefix.contiguous(), cur, indices.contiguous(), int(start)
    )
