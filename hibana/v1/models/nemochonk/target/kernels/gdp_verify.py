"""The recurrent layers' writing step (csrc/gdp_verify.cu): one row a request, or a verified block with the state
after every row."""

from __future__ import annotations

from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load


@cache
def module():
    return load("gdp_verify", "--use_fast_math")


def _row_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 and t.view(t.shape[0], -1).stride(1) == 1 else t.contiguous()


def recurrent(q, k, v, decay, beta, A_log, dt_bias, state, state_indices, *, cu_seqlens=None, inter_ssm=None,
              inter_indices=None, inplace_state: bool = True) -> torch.Tensor:
    q, k, v, decay, beta = (_row_contiguous(t) for t in (q, k, v, decay, beta))
    return module().gdp_recurrent(q, k, v, decay, beta, A_log, dt_bias, state, state_indices, cu_seqlens, inter_ssm,
                                  inter_indices, inplace_state)
