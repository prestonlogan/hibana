"""Streaming radix top-2048 selector for GLM-5.4 DSA Indexer on SM121.

Fixes both cliffs in glm54/kernels/indexer.py:
1. 2.5x register-spill cliff above width=18,432 (32K tile spilled heavily in registers).
2. Eager PyTorch argsort fallback above width=32,768 (works seamlessly up to 256K+).

Bit-exact with glm54/kernels/indexer.select() (lowest-index tie breaking, sorted output
indices, identical -0.0/+0.0 tie handling, and optional device cursor masking).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hibana.v1.models.glm54.target.kernels.indexer import _ordered_bits, select as _orig_select


@triton.jit
def _streaming_radix(
    SCORES,
    OUT,
    WIDTH,
    STRIDE,
    CURSOR,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    src = SCORES + row.to(tl.int64) * STRIDE
    bucket = tl.arange(0, 256)
    offs_base = tl.arange(0, CHUNK)

    prefix = tl.full((), 0, tl.uint32)
    wanted = tl.full((), 2048, tl.int32)

    # 4 streaming MSB->LSB 8-bit radix passes find exact 32-bit threshold (prefix) + remaining tie budget (wanted).
    for p in tl.static_range(4):
        shift = 24 - 8 * p
        if p == 0:
            mask_u32 = tl.full((), 0x00000000, tl.uint32)
        elif p == 1:
            mask_u32 = tl.full((), 0xFF000000, tl.uint32)
        elif p == 2:
            mask_u32 = tl.full((), 0xFFFF0000, tl.uint32)
        else:
            mask_u32 = tl.full((), 0xFFFFFF00, tl.uint32)

        hist = tl.zeros((256,), dtype=tl.int32)
        for base in tl.range(0, WIDTH, CHUNK):
            cols = base + offs_base
            valid = cols < WIDTH
            vals = tl.load(src + cols, mask=valid, other=-float("inf"))
            bits = _ordered_bits(vals)
            live = valid & ((bits & mask_u32) == prefix)
            digit = (255 - ((bits >> shift) & 255)).to(tl.int32)
            hist += tl.histogram(tl.where(live, digit, 255), 256)

        pivot = tl.sum((tl.cumsum(hist, axis=0) < wanted).to(tl.int32), axis=0)
        wanted -= tl.sum(tl.where(bucket < pivot, hist, 0), axis=0)
        prefix = prefix | ((255 - pivot).to(tl.uint32) << shift)

    # Final streaming compaction pass in ascending column order -> sorted top-2048 output!
    better_carry = tl.full((), 0, tl.int32)
    tie_carry = tl.full((), 0, tl.int32)
    for base in tl.range(0, WIDTH, CHUNK):
        cols = base + offs_base
        valid = cols < WIDTH
        vals = tl.load(src + cols, mask=valid, other=-float("inf"))
        bits = _ordered_bits(vals)
        better = valid & (bits > prefix)
        tie = valid & (bits == prefix)

        # Within a single CHUNK <= 8192, packed 16-bit cumsum never overflows.
        packed = (better.to(tl.int32) << 16) | tie.to(tl.int32)
        scan = tl.cumsum(packed, axis=0)
        b_scan = (scan >> 16) + better_carry
        t_scan = (scan & 65535) + tie_carry

        take = better | (tie & (t_scan <= wanted))
        slots = b_scan + tl.minimum(t_scan, wanted) - 1
        ids = cols
        if CURSOR is not None:
            ids = tl.where(cols <= tl.load(CURSOR) + row, cols, -1)
        tl.store(OUT + row * 2048 + slots, ids, mask=take)

        total = tl.sum(packed, axis=0)
        better_carry += total >> 16
        tie_carry += total & 65535


def select_streaming(scores: torch.Tensor, *, cursor=None, chunk: int = 4096) -> torch.Tensor:
    """Drop-in replacement for indexer.select() with streaming radix for width > 18,432."""
    if scores.ndim != 2 or scores.dtype != torch.float32 or scores.stride(1) != 1:
        raise ValueError("Expected contiguous-row float32 scores [N, width]")
    if chunk < 256 or chunk > 32768 or (chunk & (chunk - 1)) != 0:
        raise ValueError(f"chunk must be a power of 2 in [256, 32768] (got {chunk})")
    n, width = scores.shape
    if width <= 18432:
        return _orig_select(scores, cursor=cursor)
    out = torch.empty((n, 2048), dtype=torch.int32, device=scores.device)
    _streaming_radix[(n,)](
        scores,
        out,
        width,
        scores.stride(0),
        cursor,
        chunk,
        num_warps=8,
        num_stages=2,
    )
    return out
