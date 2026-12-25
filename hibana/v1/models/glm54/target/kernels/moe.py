"""SM120 NVFP4 routed experts for GLM-5.4, including the ordered top-8 sum."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import torch

_SOURCE = Path(__file__).with_name("csrc") / "moe_nvfp4.cu"
_HEADER = _SOURCE.with_suffix(".cuh")
MAX_ROWS = 8


@lru_cache(maxsize=2)
def module(arch: int):
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if arch not in (120, 121):
        raise ValueError(f"Expected SM120 or SM121, got SM{arch}")
    rev = hashlib.sha256(_SOURCE.read_bytes() + _HEADER.read_bytes()).hexdigest()[:16]
    return load(
        name=f"glm54_nvfp4_moe_{abi_tag()}_{rev}_sm{arch}a",
        sources=sources([_SOURCE], [_HEADER]),
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            f"-gencode=arch=compute_{arch}a,code=sm_{arch}a",
        ],
    )


def bind(w13: torch.Tensor, w2: torch.Tensor, *, prefetch8=False):
    """Return the native kernel for full or TP4 experts, or None for an unsupported shape."""
    if not w13.is_cuda or w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        return None
    if w2.ndim != 3 or w2.shape[:2] != (256, 6144) or w2.shape[2] not in (256, 1024):
        return None
    if w13.shape != (256, 4 * w2.shape[2], 3072):
        return None
    major, minor = torch.cuda.get_device_capability(w13.device)
    arch = 10 * major + minor
    if arch not in (120, 121):
        return None
    return module(arch).moe8 if prefetch8 else module(arch).moe
