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


def _row_contig(t):
    return t if t.stride(-1) == 1 and t.view(t.shape[0], -1).stride(1) == 1 else t.contiguous()


def recurrent(q, k, v, decay, beta, A_log, dt_bias, state, state_indices,
              cu_seqlens=None, inter_ssm=None, inter_indices=None, inplace_state: bool = True, *, layer: int = 0) -> torch.Tensor:
    return module().gdp_recurrent(
        _row_contig(q), _row_contig(k), _row_contig(v), _row_contig(decay), _row_contig(beta),
        A_log, dt_bias, state, state_indices, cu_seqlens, inter_ssm, inter_indices, inplace_state, layer,
    )


def verify_no_inter(q, k, v, decay, beta, A_log, dt_bias, state, slots, cu_seqlens, scratch, replay):
    """Verify against committed state and save only the BF16 inputs needed to update it."""
    inputs, params = replay
    return module().gdp_verify_no_inter(
        _row_contig(q), _row_contig(k), _row_contig(v), _row_contig(decay), _row_contig(beta),
        A_log, dt_bias, state, slots, cu_seqlens, scratch, inputs, params,
    )


class AcceptedState:
    """One shared compact GDP verify window, indexed by layer and verify batch row."""

    def __init__(self, pool, batch, steps, target):
        from hibana.cache.spec_budget import gdp_replay_width

        layers, _, heads, _, _ = pool.ssm_all.shape
        device = pool.ssm_all.device
        self.batch, self.steps = batch, steps
        self.inputs = torch.empty((layers, batch, steps, gdp_replay_width(target)),
                                  dtype=torch.bfloat16, device=device)
        self.params = torch.empty((layers, 2, heads), dtype=torch.float32, device=device)
        self.layer_inputs = {lid: (self.inputs[j], self.params[j]) for j, lid in enumerate(pool.layer_ids)}

    @property
    def bytes(self):
        return self.inputs.nbytes + self.params.nbytes

    def run(self, pool, slots, counts):
        """Commit private slots for host counts or device acceptance, including zero-count padding."""
        module().gdp_commit_recompute(self.inputs, self.params, pool.ssm_all, slots, counts)
