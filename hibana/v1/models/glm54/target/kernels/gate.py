# SPDX-License-Identifier: Apache-2.0
# Based on SGLang moe_fused_gate.py (d02244e9373b), specialized here for the
# GLM-5.4 noaux_tc sigmoid gate with one group and no fused shared expert.
"""Deterministic top-8 sigmoid routing for 256 scores."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gate(X, BIAS, IDX, W):
    n = tl.program_id(0)
    col = tl.arange(0, 256)
    slot = tl.arange(0, 8)
    score = tl.load(X + n * 256 + col)
    key = score + tl.load(BIAS + col)
    chosen = tl.zeros([8], tl.int32)
    weights = tl.zeros([8], tl.float32)
    denom = tl.full([], 0.0, tl.float32)
    for j in tl.static_range(8):
        best = tl.max(key, 0)
        idx = tl.min(tl.where(key == best, col, 256), 0)
        # Guard against an all-NaN row so IDX never receives an out-of-bounds expert ID (256).
        idx = tl.where(idx < 256, idx, j)
        raw = tl.sum(tl.where(col == idx, score, 0.0), 0)
        chosen = tl.where(slot == j, idx, chosen)
        weights = tl.where(slot == j, raw, weights)
        denom += raw
        key = tl.where(col == idx, -float("inf"), key)
    scale = libdevice.rcp_rn(tl.where(denom > 0.0, denom, 1.0))
    tl.store(IDX + n * 8 + slot, chosen)
    tl.store(W + n * 8 + slot, (weights * scale) * 2.5)


def select(scores, bias, *, warps=1):
    if scores.ndim != 2 or scores.shape[1] != 256 or scores.dtype != torch.float32 or not scores.is_contiguous():
        raise ValueError("Expected contiguous float32 logits [N,256]")
    if bias.shape != (256,) or bias.dtype != torch.float32 or not bias.is_contiguous():
        raise ValueError("Expected contiguous float32 correction bias [256]")
    ids = torch.empty(len(scores), 8, device=scores.device, dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)
    # Preserve the CUDA sigmoid's exact FP32 rounding before biasing the ranking.
    _gate[(len(scores),)](scores.sigmoid(), bias, ids, weights, num_warps=warps)
    return ids, weights
