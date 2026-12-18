"""Native streaming Blackwell sm_121a MXFP8 GEMV for decode & speculative verify (M = 1..8)."""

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
