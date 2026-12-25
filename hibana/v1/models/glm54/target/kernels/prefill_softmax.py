"""Sparse TP4 probability rounding for the pinned GB10 ATen softmax kernels.

Both widths keep the FP32 exponential, denominator and division. Write the
BF16 probability once so each value tile can consume it without another cast.
"""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _prefix(SCORES, OUT):
    # ATen uses one warp per 2048-column row. Each lane first adds 64
    # exponentials in column order, then the warp performs its XOR tree.
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    offset = rows[:, None] * 2048 + tl.arange(0, 32)[None, :]
    values = ()
    largest = tl.full((4, 32), -float("inf"), tl.float32)
    for i in tl.static_range(64):
        x = tl.load(SCORES + offset + i * 32)
        values += (x,)
        largest = tl.maximum(largest, x)
    mx = tl.max(largest, axis=1)
    exps = ()
    lanes = tl.full((4, 32), 0.0, tl.float32)
    for i in tl.static_range(64):
        e = libdevice.exp(values[i] - mx[:, None])
        exps += (e,)
        lanes += e
    denominator = tl.sum(lanes, axis=1)
    if OUT is None:
        # All lanes have consumed this row. Reuse its first half for BF16.
        tl.debug_barrier()
        dst = SCORES.to(tl.pointer_type(tl.bfloat16)) + offset + rows[:, None] * 2048
    else:
        dst = OUT + offset
    for i in tl.static_range(64):
        tl.store(dst + i * 32, tl.div_rn(exps[i], denominator[:, None]))


@triton.jit
def _window(SCORES, OUT):
    # ATen uses a 1024-thread block for 2176 columns. Four physical warps
    # process eight groups of four logical warps, preserving both reductions.
    first = tl.program_id(0) * 2176
    lane = tl.arange(0, 4)[:, None] * 32 + tl.arange(0, 32)[None, :]
    tail = tl.load(SCORES + first + 2048 + lane)
    largest = tail
    left = ()
    right = ()
    for i in tl.static_range(8):
        offset = first + i * 128 + lane
        a = tl.load(SCORES + offset)
        b = tl.load(SCORES + offset + 1024)
        left += (a,)
        right += (b,)
        largest = tl.maximum(largest, tl.maximum(a, b))
    mx = tl.max(tl.max(largest, axis=1), axis=0)
    e_tail = libdevice.exp(tail - mx)
    p = ()
    q = ()
    sums = ()
    for i in tl.static_range(8):
        u = libdevice.exp(left[i] - mx)
        v = libdevice.exp(right[i] - mx)
        p += (u,)
        q += (v,)
        pair = u + v
        if i == 0:
            pair += e_tail
        sums += (tl.sum(pair, axis=1),)
    # The 32 warp partials combine at offsets 16, 8, 4, 2 and 1.
    even = (sums[0] + sums[4]) + (sums[2] + sums[6])
    odd = (sums[1] + sums[5]) + (sums[3] + sums[7])
    denominator = tl.sum(even + odd, axis=0)
    if OUT is None:
        tl.debug_barrier()
        dst = SCORES.to(tl.pointer_type(tl.bfloat16)) + first * 2 + lane
    else:
        dst = OUT + first + lane
    for i in tl.static_range(8):
        tl.store(dst + i * 128, tl.div_rn(p[i], denominator))
        tl.store(dst + i * 128 + 1024, tl.div_rn(q[i], denominator))
    tl.store(dst + 2048, tl.div_rn(e_tail, denominator))


def probability_buffer(scratch):
    """Keep each row at its FP32 byte stride, regardless of probability dtype."""
    mode = os.environ.get("GLM54_PREFILL_SOFTMAX", "torch")
    if mode == "torch":
        return scratch
    if mode != "bf16":
        raise ValueError("Expected GLM54_PREFILL_SOFTMAX=torch or bf16")
    if (
        not scratch.is_cuda
        or scratch.dtype != torch.float32
        or not scratch.is_contiguous()
        or scratch.ndim != 3
        or scratch.shape[1] != 16
        or scratch.shape[2] not in (2048, 2176)
    ):
        raise ValueError("Expected contiguous FP32 CUDA scores [rows,16,2048 or 2176]")
    return scratch.view(torch.bfloat16)[..., : scratch.shape[-1]]


def _normalize(scores, out):
    width = scores.shape[-1]
    rows = len(scores) * 16
    kernel, blocks = (_prefix, rows // 4) if width == 2048 else (_window, rows)
    # Preserve subnormals in the libdevice exponential before BF16 rounding.
    kernel[(blocks,)](scores, out, num_warps=4, num_stages=1, enable_reflect_ftz=False)
    return out


def probabilities(scores, buffer):
    """Normalize active rows of the scratch allocated by prefill_mla."""
    if buffer.dtype == torch.float32:
        return torch.softmax(scores, dim=-1, out=scores)
    _normalize(scores, None)
    return buffer[: len(scores)]
