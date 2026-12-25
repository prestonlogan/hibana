"""SM120/121 grouped NVFP4 routed prefill, specialized for GLM-5.4 TP4."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import weakref
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import torch

_CSRC = Path(__file__).with_name("csrc")
_SOURCES = [
    _CSRC / "moe_prefill.cu",
    _CSRC / "moe_prefill_gemm.cu",
    _CSRC / "moe_prefill_tma.cu",
    _CSRC / "moe_prefill_up.cu",
]
_HEADERS = [
    _CSRC / "moe_nvfp4.cuh",
    _CSRC / "moe_prefill_gemm.cuh",
    _CSRC / "moe_prefill_load.cuh",
    _CSRC / "moe_prefill_tma.cuh",
    _CSRC / "moe_prefill_up.cuh",
]
MIN_ROWS = 1024
MAX_ROWS = 16384
_TMA = os.environ.get("GLM54_PREFILL_TMA", "0") == "1"
_TMA_UP = os.environ.get("GLM54_PREFILL_TMA_UP", "0") == "1"
_FIRST_BANK = ContextVar("glm54_first_bank", default=None)


def set_tma(enabled: bool) -> None:
    """Switch existing grouped5 bindings between synchronized requests."""
    global _TMA
    if type(enabled) is not bool:
        raise TypeError("TMA selection requires a bool")
    _TMA = enabled


def set_tma_up(enabled: bool) -> None:
    """Enable gathered up/gate while TMA is active, between synchronized requests."""
    global _TMA_UP
    if type(enabled) is not bool:
        raise TypeError("TMA up selection requires a bool")
    _TMA_UP = enabled


def first_bank(routed, x, ids, weights, side_stream):
    """Request a stream dependency from this exact grouped5 call, if available.

    Keep Routed's dispatch and any outer profiling wrappers intact. A paired
    expert can invoke two inner shards and return a different tensor. Only
    accept a wait for the actual returned tensor, without retaining a shard.
    """
    result, stream, rows = None, None, 0

    def launch(op, args):
        nonlocal result, stream, rows
        if result is not None or args[0] is not x or args[1] is not ids or args[-1] is not weights:
            return None
        stream = side_stream()
        value, rows = op.prefill_first_bank(stream, _TMA_UP, *args)
        result = weakref.ref(value)
        return value

    token = _FIRST_BANK.set(launch)
    try:
        value = routed(x, ids, weights)
    finally:
        _FIRST_BANK.reset(token)
    if result is not None and result() is value and rows == (len(x) + 1) // 2:
        return value, stream, rows
    return value, None, 0


@lru_cache(maxsize=2)
def module(arch: int):
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if arch not in (120, 121):
        raise ValueError(f"Expected SM120 or SM121, got SM{arch}")
    spec = importlib.util.find_spec("flashinfer")
    if not spec or not spec.origin:
        raise RuntimeError("GLM54_PREFILL_MOE=grouped requires FlashInfer CUTLASS headers")
    cutlass = Path(spec.origin).parent / "data/cutlass"
    includes = [cutlass / "include", cutlass / "tools/util/include"]
    if not all(d.is_dir() for d in includes):
        raise RuntimeError(f"Missing CUTLASS headers in {cutlass}")
    digest = hashlib.sha256(importlib.metadata.version("flashinfer-python").encode())
    for f in _SOURCES + _HEADERS:
        digest.update(f.read_bytes())
    rev = digest.hexdigest()[:16]
    return load(
        name=f"glm54_nvfp4_prefill_{abi_tag()}_{rev}_sm{arch}a",
        sources=sources(_SOURCES, _HEADERS),
        extra_include_paths=[str(d) for d in includes],
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "--use_fast_math",
            "--expt-extended-lambda",
            "--diag-suppress=2908",
            f"-gencode=arch=compute_{arch}a,code=sm_{arch}a",
        ],
        extra_ldflags=["-lcuda"],
    )


def bind(w13: torch.Tensor, w2: torch.Tensor, *, grouped4: bool = False, grouped5: bool = False):
    if not w13.is_cuda or w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        return None
    if w13.shape != (256, 1024, 3072) or w2.shape != (256, 6144, 256):
        return None
    major, minor = torch.cuda.get_device_capability(w13.device)
    arch = 10 * major + minor
    if arch not in (120, 121):
        return None
    if grouped5:
        op = module(arch)
        if arch != 121:
            return op.prefill5

        def prefill5(*args):
            if not _TMA:
                return op.prefill5(*args)
            launch = _FIRST_BANK.get()
            if launch is not None:
                value = launch(op, args)
                if value is not None:
                    return value
            return (op.prefill_tma_up if _TMA_UP else op.prefill_tma)(*args)

        return prefill5
    return module(arch).prefill4 if grouped4 else module(arch).prefill
