"""Select the query schedule on device for the long, full TP4 prefill tiles.

A compact working set uses the same paired QK and shared KV loads as the
16K path. If the sampled positions exceed the cache budget, traverse one
128-key stripe across 192 queries before loading the next stripe. The
sorted, causal indices then keep nearby queries on similar prefix rows.
Neither schedule changes the key order within a head or the softmax.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hibana.v1.models.glm54.target.kernels import pair_keys, pair_values, prefill_maps
from hibana.v1.models.glm54.target.kernels.mla_prefill import PAIR_ROWS, _values
from hibana.v1.models.glm54.target.kernels.pair_keys import _scores
from hibana.v1.models.glm54.target.kernels.prefill_softmax import _prefix, _window, probability_buffer

_GROUP = 4 * PAIR_ROWS


@triton.jit(do_not_specialize_on_alignment=["START"])
def _paired(Q, PREFIX, INDICES, PACKED, LENGTHS, OUT, START, WIDE, STRIDE: tl.constexpr):
    if tl.load(WIDE) != 0:
        return
    _scores(Q, PREFIX, INDICES, PACKED, LENGTHS, OUT, START, STRIDE, True)


@triton.jit(do_not_specialize_on_alignment=["START"])
def _stripes(Q, PREFIX, INDICES, OUT, START, WIDE, STRIDE: tl.constexpr):
    if tl.load(WIDE) == 0:
        return
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    idx = tl.load(INDICES + row * 2048 + col).to(tl.int32)
    valid = (idx >= 0) & (idx <= START + row)
    keys = tl.where(valid, idx, 0)
    heads = row * 16 + tl.arange(0, 16)
    acc = tl.full((16, 128), 0.0, tl.float32)
    for off in tl.static_range(0, 576, 64):
        d = off + tl.arange(0, 64)
        q = tl.load(Q + heads[:, None] * 576 + d[None, :])
        k = tl.load(PREFIX + keys[:, None] * 576 + d[None, :])
        acc = tl.dot(q, tl.trans(k), acc)
    values = tl.where(valid[None, :], acc * 0.0625, -float("inf"))
    tl.store(OUT + heads[:, None] * STRIDE + col[None, :], values)


@triton.jit
def _softmax(SCORES, SKIP, WIDE, STRIDE: tl.constexpr):
    # The compact branch reuses the same 48 score rows for each block.
    # The striped branch retains all 192 rows for one channel-major PV.
    addr = SCORES + tl.load(WIDE) * SKIP * 16 * STRIDE
    if STRIDE == 2048:
        _prefix(addr, None)
    else:
        _window(addr, None)


@triton.jit
def _striped_values(P, PREFIX, CURRENT, INDICES, START, OUT, WIDE, STRIDE: tl.constexpr, RING: tl.constexpr):
    if tl.load(WIDE) == 0:
        return
    _values(P, PREFIX, CURRENT, INDICES, START, OUT, STRIDE, RING, False, 32, 128, STRIDE * 2, True, False)


def striped(q, prefix, current, indices, start, ring):
    """Called by prefill_mla for aligned static 512-row Q and KV on GB10."""
    keys = pair_keys.module()
    values = pair_values.module().block
    packed, counts, gather = prefill_maps.prepare(indices, start, keys, values)
    wide = values.wide(indices)
    cur = current if current is not None else prefix
    stride = 2176 if current is not None else 2048
    out = q.new_empty(512, 16, 512)
    scratch = q.new_empty((_GROUP, 16, stride), dtype=torch.float32)
    buffer = probability_buffer(scratch)
    for lo in range(0, 512, _GROUP):
        n = min(_GROUP, 512 - lo)
        _stripes[(n, 16)](
            q[lo:], prefix, indices[lo:], scratch, start + lo, wide, stride, num_warps=4, num_stages=1
        )
        for offset in range(0, n, PAIR_ROWS):
            rows = min(PAIR_ROWS, n - offset)
            pos = lo + offset
            _paired[(32, rows // 2)](
                q[pos:],
                prefix,
                indices[pos:],
                packed[pos:],
                counts[pos // 2 :],
                scratch,
                start + pos,
                wide,
                stride,
                num_warps=4,
                num_stages=1,
            )
            if current is not None:
                if not keys.striped_window(
                    q[pos : pos + rows], cur, start + pos, ring, scratch, wide, offset
                ):
                    raise ValueError("Unexpected current bank layout in striped prefill")
            blocks = rows * (4 if stride == 2048 else 16)
            _softmax[(blocks,)](
                scratch, offset, wide, stride, num_warps=4, num_stages=1, enable_reflect_ftz=False
            )
            values.narrow(
                buffer[:rows], prefix, cur, gather[pos:], counts[pos // 2 :], start + pos, out[pos:], wide
            )
        _striped_values[(n, 4)](
            buffer,
            prefix,
            cur,
            indices[lo:],
            start + lo,
            out[lo:],
            wide,
            stride,
            ring,
            num_warps=4,
            num_stages=2,
        )
    return out
