# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's steps between its projections: the sandwich norms with their residual, and the attention output gate."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sandwich_kernel(Y, R, Post, Next, Out, post_eps, next_eps, stride_y, stride_r, W: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    r_at = R + row * stride_r
    if ADD:
        y_at = Y + row * stride_y
        total = 0.0
        for i in tl.static_range(0, W, BLOCK):
            at = i + tl.arange(0, BLOCK)
            y = tl.load(y_at + at, mask=at < W, other=0.0).to(tl.float32)
            total += tl.sum(y * y)
        scale = tl.rsqrt(total / W + post_eps)
    total = 0.0
    for i in tl.static_range(0, W, BLOCK):
        at = i + tl.arange(0, BLOCK)
        live = at < W
        r = tl.load(r_at + at, mask=live, other=0.0)
        if ADD:
            y = tl.load(y_at + at, mask=live, other=0.0).to(tl.float32) * scale * tl.load(Post + at, mask=live, other=0.0)
            r = (r.to(tl.float32) + y.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            tl.store(r_at + at, r, mask=live)
        r = r.to(tl.float32)
        total += tl.sum(r * r)
    scale = tl.rsqrt(total / W + next_eps)
    for i in tl.static_range(0, W, BLOCK):
        at = i + tl.arange(0, BLOCK)
        live = at < W
        r = tl.load(r_at + at, mask=live, other=0.0).to(tl.float32)
        tl.store(Out + row * W + at, (r * scale * tl.load(Next + at, mask=live, other=0.0)).to(tl.bfloat16), mask=live)


def sandwich(y: torch.Tensor | None, residual: torch.Tensor, post: torch.Tensor | None, following: torch.Tensor,
             post_eps: float, eps: float) -> torch.Tensor:
    """residual += BF16(rms(y) * post), in place, then rms(residual) * following: a sublayer's output normalized into
    the stream and the next sublayer's input, BF16 [T, W] with FP32 weights. Without `y`, the input norm alone."""
    width = residual.shape[1]
    out = torch.empty_like(residual)
    add = y is not None
    _sandwich_kernel[(residual.shape[0],)](y if add else residual, residual, post if add else following, following, out, post_eps, eps,
                                           y.stride(0) if add else 0, residual.stride(0), W=width, BLOCK=2048, ADD=add, num_warps=8)
    return out


@triton.jit
def _gate_kernel(X, Gate, Out, stride_g, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * N + at).to(tl.float32)
    g = tl.load(Gate + row * stride_g + at).to(tl.float32)
    tl.store(Out + row * N + at, (x / (1.0 + tl.exp(-g))).to(tl.bfloat16))


def gated(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """BF16(x * sigmoid(gate)): x [T, N] contiguous, gate [T, N] of any row stride; N a multiple of 1,024."""
    rows, n = x.shape
    out = torch.empty_like(x)
    _gate_kernel[(rows, n // 1024)](x, gate, out, gate.stride(0), N=n, BLOCK=1024, num_warps=4)
    return out
