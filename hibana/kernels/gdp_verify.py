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
    def _row_contig(t):
        return t if (t.stride(-1) == 1 and t.view(t.shape[0], -1).stride(1) == 1) else t.contiguous()
    return module().gdp_recurrent(
        _row_contig(q), _row_contig(k), _row_contig(v), _row_contig(decay), _row_contig(beta),
        A_log, dt_bias, state, state_indices, cu_seqlens, inter_ssm, inter_indices, inplace_state,
    )
