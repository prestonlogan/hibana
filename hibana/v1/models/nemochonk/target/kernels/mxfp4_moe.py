"""The MXFP4 experts (csrc/mxfp4_moe.cu, up to 64 rows, and csrc/mxfp4_moe_prefill.cu for prompts) and the router's
top-k."""

from __future__ import annotations

from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load

MAX_ROWS = 64
ROUTE_ROWS = 8
PREFILL_ROWS = 128  # rows a tile in mxfp4_moe_prefill.cu


@cache
def module():
    return load("mxfp4_moe", "--maxrregcount=64")


@cache
def prefill_module():
    return load("mxfp4_moe_prefill")


def route_512(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, topk: int, scale: float):
    """(routing weights, expert ids) of up to ROUTE_ROWS rows over 512 experts."""
    return module().router_topk512(x.contiguous(), w.contiguous(), bias.contiguous(), int(topk), float(scale))


def topk_512(biased: torch.Tensor, scores: torch.Tensor, topk: int, scale: float):
    return module().topk_512(biased, scores, int(topk), float(scale))


def by_column(w2: torch.Tensor, s2: torch.Tensor):
    """The experts' second projection stored by input column: the activation before it leaves most columns zero."""
    return module().transpose_w2_col(w2.contiguous(), s2.contiguous())


def experts(x, topk_ids, topk_weights, w1, s1, w2_col, s2_col, clamp_scale: float) -> torch.Tensor:
    """Each row's weighted sum of its experts, for up to MAX_ROWS rows."""
    return module().mxfp4_moe_small_sparse(x.contiguous(), topk_ids.to(torch.int32).contiguous(),
                                           topk_weights.float().contiguous(), w1, s1, w2_col, s2_col, float(clamp_scale))
