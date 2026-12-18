"""Native CUDA Gated DeltaProduct (K=128, V=64, H=3) decode and speculative verify kernel."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "gdp_verify.cu"


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_gdp_verify_{rev}", sources=[str(_SRC)],
                extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


def recurrent(q, k, v, decay, beta, A_log, dt_bias, state, state_indices,
              cu_seqlens=None, inter_ssm=None, inter_indices=None, inplace_state: bool = True) -> torch.Tensor:
    return module().gdp_recurrent(
        q.contiguous(), k.contiguous(), v.contiguous(), decay.contiguous(), beta.contiguous(),
        A_log, dt_bias, state, state_indices, cu_seqlens, inter_ssm, inter_indices, inplace_state,
    )
