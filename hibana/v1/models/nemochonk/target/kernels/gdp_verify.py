"""The recurrent layers' writing step (csrc/gdp_verify.cu): one row a request, or a verified block whose accepted rows a
commit replays. The state in memory is FP16, every store rounded at random in proportion."""

from __future__ import annotations

from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load


@cache
def module():
    return load("gdp_verify", "--use_fast_math")


def replay_width(heads: int) -> int:
    """The values of one verified row that `commit` replays: three keys and values, the decay and three betas a head."""
    return heads * (3 * (128 + 64) + 1 + 3)


def _row_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 and t.view(t.shape[0], -1).stride(1) == 1 else t.contiguous()


def recurrent(q, k, v, decay, beta, A_log, dt_bias, state, slots, layer: int, saved: torch.Tensor | None = None) -> torch.Tensor:
    """One row a slot, its state updated in place; with `saved` [slots, steps, replay_width] BF16, the same number of rows
    a slot from states that stay as they are, their inputs kept there."""
    q, k, v, decay, beta = (_row_contiguous(t) for t in (q, k, v, decay, beta))
    return module().gdp_recurrent(q, k, v, decay, beta, A_log, dt_bias, state, slots, layer, saved)


def commit(saved: torch.Tensor, gates: torch.Tensor, state: torch.Tensor, slots: torch.Tensor, counts: torch.Tensor) -> None:
    """Every layer's state after each slot's first `counts` saved rows. gates [layers, 2, heads]: A_log and dt_bias."""
    module().gdp_commit(saved, gates, state, slots, counts)


def store(states: torch.Tensor, pool: torch.Tensor, slots: torch.Tensor, layer: int) -> None:
    """FP32 `states` to `slots` of one layer's pool."""
    module().gdp_store(states.contiguous(), pool, slots, layer)
