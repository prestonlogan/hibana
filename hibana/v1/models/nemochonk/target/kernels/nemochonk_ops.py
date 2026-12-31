"""Small fused steps (csrc/nemochonk_ops.cu): the residual stream's norms, the activation, the output head's rescoring,
the drafter's attention and the commit of a verified block's recurrent state."""

from __future__ import annotations

from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load


@cache
def module():
    return load("nemochonk_ops")


def wide_write_read_rms(*args):
    return module().wide_write_read_rms(*args)


def gated_rms_norm_64(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """rms_norm(x * silu(gate)) * w over groups of 64 columns."""
    return module().gated_rms_norm_64(x, gate, w, float(eps))


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    return module().clamped_relu2(x, float(scale))


def bf16_gather_dot(x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """x[i] . w[ids[i, j]], FP32."""
    return module().bf16_gather_dot(x.contiguous(), w, ids.contiguous())


def mqa_decode(q, k_cache, v_cache, kv_pages, kv_lens, part_o, part_m, part_l, scale: float):
    """One row's dense attention over up to 8,192 cached tokens, in 8 splits; `part_*` are its scratch."""
    return module().mqa_decode(q, k_cache, v_cache, kv_pages, kv_lens, part_o, part_m, part_l, float(scale))


def gdp_commit_states(ssm_dst, ssm_src, conv_dst, conv_src, meta, any_ssm: bool):
    """Each `meta` row (request, slot, last kept row, copy the recurrent state): the verified state to its slot."""
    return module().gdp_commit_states(ssm_dst, ssm_src, conv_dst, conv_src, meta, bool(any_ssm))
