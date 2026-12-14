"""Flash-Next's HyperConnection.mix for calls of at most 16 rows in two CUDA launches (csrc/hyper_mix_cuda.cu for 1-4
rows, csrc/hyper_mix_tc.cu's tensor-core kernels for 5-16), compiled on first use. Rank 256 and 320 are supported.

Against the fused chain (quantize, down GEMV, silu, quantize, up GEMV, gate_mean) the activations stay BF16: the
weights' FP8 bits are the same, the activations' are not, so the output differs from the chain's by the chain's own
activation rounding.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent / "csrc"


@lru_cache(maxsize=2)
def _module(source: str):
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    src = _DIR / source
    # One build per source revision (as kernels/w3.py): checkouts of different revisions share the build cache.
    revision = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_{src.stem}_{revision}", sources=[str(src)], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


def _module_small():
    return _module("hyper_mix_cuda.cu")


def _module_tc():
    return _module("hyper_mix_tc.cu")


def hyper_mix_fp8_cuda(normed: torch.Tensor, w_down: torch.Tensor, s_down: torch.Tensor, w_up: torch.Tensor, s_up: torch.Tensor,
                       hidden: int) -> torch.Tensor:
    """normed: BF16 [M<=16, 4 * hidden]; w_down [320, 4 * hidden] and w_up [4 * hidden, 320] FP8 with their per-tensor
    scales, per tensor or per output row, producing BF16 [M, hidden]."""
    sd, su = s_down.reshape(-1).contiguous(), s_up.reshape(-1).contiguous()
    if normed.shape[0] <= 4 and os.environ.get("HIBANA_HYPER_TC_ALL", "0") != "1":
        return _module("hyper_mix_cuda.cu").hyper_mix_fp8(normed.contiguous(), w_down, sd, w_up, su, int(hidden))
    return _module("hyper_mix_tc.cu").hyper_mix_tc(normed.contiguous(), w_down, sd, w_up, su, int(hidden))


def hyper_mix_nvfp4_cuda(normed: torch.Tensor, down: tuple, up: tuple, hidden: int) -> torch.Tensor:
    """normed: BF16 [M<=16, 4 * hidden]; down/up: (w_pack, sf_pack, inv_gs) NVFP4 packs -> BF16 [M, hidden]."""
    wdp, sdfp, gd = down
    wup, sufp, gu = up
    return _module_tc().hyper_mix_nvfp4_tc(normed.contiguous(), wdp, sdfp, gd.reshape(1).contiguous(),
                                           wup, sufp, gu.reshape(1).contiguous(), int(hidden))
