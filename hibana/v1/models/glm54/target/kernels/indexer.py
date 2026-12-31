"""Single-request, contiguous GLM DSA logits on SM121."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rope(X, COS, SIN, OUT, START, ROWS, HEADS: tl.constexpr, B: tl.constexpr, DYNAMIC: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.arange(0, 128)
    addr = rows[:, None] * 128 + cols[None, :]
    start = tl.load(START) if DYNAMIC else START
    angle = (start + rows // HEADS)[:, None] * 32 + ((cols[None, :] // 2) % 32)
    valid = rows[:, None] < ROWS
    x = tl.load(X + addr, mask=valid, other=0.0).to(tl.float32)
    partner = tl.load(X + (addr ^ 1), mask=valid, other=0.0).to(tl.float32)
    c = tl.load(COS + angle, mask=valid, other=0.0)
    s = tl.load(SIN + angle, mask=valid, other=0.0)
    r = x * c + tl.where((cols[None, :] & 1) == 0, -partner, partner) * s
    tl.store(OUT + addr, tl.where(cols[None, :] < 64, r, x), mask=valid)


@triton.jit
def _quant(
    X,
    GATES,
    OUT,
    SCALE,
    ROWS,
    START,
    GATE_STRIDE: tl.constexpr,
    KEY: tl.constexpr,
    B: tl.constexpr,
    DYNAMIC: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    addr = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    valid = row < ROWS
    x = tl.load(X + addr, mask=valid[:, None], other=0.0) * 0.08838834764831845
    if KEY:
        x = x.to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1.0e-4) * (1.0 / 448.0)
    normalized = x * tl.div_rn(1.0, scale)[:, None]
    codes = tl.minimum(tl.maximum(normalized, -448.0), 448.0).to(tl.float8e4nv)
    start = tl.load(START) if DYNAMIC else START
    tl.store(OUT + start * 128 + addr, codes.to(tl.bfloat16), mask=valid[:, None])
    if not KEY:
        gate = tl.load(GATES + row // 32 * GATE_STRIDE + row % 32, mask=valid, other=0.0)
        scale = gate.to(tl.float32) * 0.015625 * scale
    tl.store(SCALE + start + row, scale, mask=valid)


def _rotate(m, x, start):
    count = x.numel() // 128
    rotated = torch.empty_like(x, dtype=torch.float32)
    b = 1 if count < 512 else 8
    _rope[(triton.cdiv(count, b),)](
        x,
        m.cos,
        m.sin,
        rotated,
        start,
        count,
        x.shape[1],
        b,
        isinstance(start, torch.Tensor),
        num_warps=1 if b == 1 else 4,
        enable_fp_fusion=False,
    )
    return rotated @ m.hadamard


def store_keys(m, x, start):
    from hibana.v1.models.glm54.target.indexer import _project

    k, gates = _project(x, m.wkg).split((128, 32), -1)
    k = F.layer_norm(k.float(), (128,), m.norm_weight, m.norm_bias, eps=1e-6)
    transformed = _rotate(m, k[:, None], start)
    _quant[(len(x),)](
        transformed,
        gates,
        m.keys,
        m.scales,
        len(x),
        start,
        0,
        True,
        1,
        isinstance(start, torch.Tensor),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return gates[: len(x)]


def prepare_queries(m, q_norm, gates, start):
    from hibana.v1.models.glm54.target.indexer import _project

    q = _project(q_norm, m.wq).view(-1, 32, 128)
    transformed = _rotate(m, q, start)
    n = len(q_norm)
    out = torch.empty_like(q[:n])
    weights = torch.empty((n, 32), device=q.device, dtype=torch.float32)
    b = 1 if n < 16 else 8
    _quant[(triton.cdiv(n * 32, b),)](
        transformed,
        gates,
        out,
        weights,
        n * 32,
        0,
        gates.stride(0),
        False,
        b,
        False,
        num_warps=1 if b == 1 else 4,
        enable_fp_fusion=False,
    )
    return out, weights


@triton.jit
def _head_sum(x, BQ: tl.constexpr, BK: tl.constexpr):
    # ATen reduces contiguous [Q,32,K] over heads with four interleaved
    # accumulators, each in increasing head order.
    values = x.reshape(BQ, 8, 4, BK).permute(0, 3, 2, 1).reshape(BQ, BK, 4, 2, 2, 2)
    even, odd = tl.split(values)
    e0, e2 = tl.split(even)
    e1, e3 = tl.split(odd)
    a, e = tl.split(e0)
    b, f = tl.split(e1)
    c, g = tl.split(e2)
    d, h = tl.split(e3)
    total = a + b + c + d + e + f + g + h
    even, odd = tl.split(total.reshape(BQ, BK, 2, 2))
    h0, h2 = tl.split(even)
    h1, h3 = tl.split(odd)
    return h0 + h1 + h2 + h3


@triton.jit
def _logits(
    Q,
    WEIGHTS,
    KEYS,
    SCALES,
    SCORES,
    START,
    ROWS,
    STOP,
    STRIDE,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    DYNAMIC: tl.constexpr,
):
    start = tl.load(START) if DYNAMIC else START
    valid = start + ROWS if DYNAMIC else STOP
    row = tl.program_id(1) * BQ
    keys = tl.program_id(0) * BK + tl.arange(0, BK)
    heads = row * 32 + tl.arange(0, 32 * BQ)
    dims = tl.arange(0, 128)
    q = tl.load(Q + heads[:, None] * 128 + dims[None, :], mask=heads[:, None] < ROWS * 32, other=0.0)
    k = tl.load(KEYS + keys[:, None] * 128 + dims[None, :], mask=keys[:, None] < valid, other=0.0)
    gates = tl.load(WEIGHTS + heads, mask=heads < ROWS * 32, other=0.0)
    scales = tl.load(SCALES + keys, mask=keys < valid, other=0.0)
    # Keep heads together in the dot output for the following reduction.
    # BF16 expansions preserve the CUDA reference's accumulation order.
    dots = tl.trans(tl.dot(k, tl.trans(q)))
    weighted = tl.maximum(dots, 0.0) * gates[:, None]
    value = _head_sum(weighted, BQ, BK) * scales[None, :]
    rows = row + tl.arange(0, BQ)
    value = tl.where(keys[None, :] <= start + rows[:, None], value, -float("inf"))
    tl.store(
        SCORES + rows.to(tl.int64)[:, None] * STRIDE + keys[None, :],
        value,
        mask=(keys[None, :] < STOP) & (rows[:, None] < ROWS),
    )


def logits(q, weights, keys, scales, start, *, limit=None):
    n = len(q)
    end = start + n if limit is None else limit
    bq, bk, warps = (1, 128, 8) if n == 1 else (2 if n <= 4 else 4, 128, 4)
    # An odd row stride forces scalar radix loads and spills on SM121.
    stride = triton.cdiv(end, 16) * 16
    scores = torch.empty((n, stride), dtype=torch.float32, device=q.device)
    grid = triton.cdiv(end, bk), triton.cdiv(n, bq)
    _logits[grid](
        q,
        weights,
        keys,
        scales,
        scores,
        start,
        n,
        end,
        stride,
        bq,
        bk,
        isinstance(start, torch.Tensor),
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return scores[:, :end]


@triton.jit
def _ordered_bits(x):
    # Monotone unsigned representation. Both signed zeros must tie.
    raw = x.to(tl.int32, bitcast=True)
    bits = tl.where(raw < 0, ~raw, raw ^ -2147483648).to(tl.uint32)
    return tl.where(x == 0.0, 0x80000000, bits).to(tl.uint32)


@triton.jit
def _compact(OUT, CURSOR, row, cols, better, live, wanted, base):
    # Use two 16-bit counters in one scan, as in Hibana's DSV4.1 selector.
    packed = (better.to(tl.int32) << 16) | live.to(tl.int32)
    scan = tl.cumsum(packed, axis=0) + base
    ties = scan & 65535
    take = better | (live & (ties <= wanted))
    slots = (scan >> 16) + tl.minimum(ties, wanted) - 1
    ids = cols
    if CURSOR is not None:
        ids = tl.where(cols <= tl.load(CURSOR) + row, cols, -1)
    tl.store(OUT + row * 2048 + slots, ids, mask=take)
    return tl.sum(packed, axis=0)


@triton.jit
def _radix(SCORES, OUT, WIDTH, STRIDE, CURSOR, BLOCK: tl.constexpr, TAIL: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    src = SCORES + row.to(tl.int64) * STRIDE
    bits = _ordered_bits(tl.load(src + cols, mask=cols < WIDTH, other=-float("inf")))
    live = cols < WIDTH
    better = cols < 0
    if TAIL:
        extra = BLOCK + tl.arange(0, TAIL)
        extra_bits = _ordered_bits(tl.load(src + extra, mask=extra < WIDTH, other=-float("inf")))
        extra_live = extra < WIDTH
        extra_better = extra < 0
    wanted = 2048
    bucket = tl.arange(0, 256)
    for i in tl.static_range(4):
        digit = (255 - ((bits >> (24 - 8 * i)) & 255)).to(tl.int32)
        # Inactive keys go to the last bin. They cannot affect the choice
        # since we always seek at most the number of remaining live keys.
        hist = tl.histogram(tl.where(live, digit, 255), 256)
        if TAIL:
            extra_digit = (255 - ((extra_bits >> (24 - 8 * i)) & 255)).to(tl.int32)
            hist += tl.histogram(tl.where(extra_live, extra_digit, 255), 256)
        pivot = tl.sum((tl.cumsum(hist, axis=0) < wanted).to(tl.int32), axis=0)
        wanted -= tl.sum(tl.where(bucket < pivot, hist, 0), axis=0)
        better = better | (live & (digit < pivot))
        live = live & (digit == pivot)
        if TAIL:
            extra_better = extra_better | (extra_live & (extra_digit < pivot))
            extra_live = extra_live & (extra_digit == pivot)
    carry = _compact(OUT, CURSOR, row, cols, better, live, wanted, 0)
    if TAIL:
        _compact(OUT, CURSOR, row, extra, extra_better, extra_live, wanted, carry)


def select(scores, *, cursor=None):
    if scores.ndim != 2 or scores.dtype != torch.float32 or scores.stride(1) != 1:
        raise ValueError("Expected contiguous-row float32 scores [N, width]")
    n, width = scores.shape
    if width < 2048:
        raise ValueError(f"select requires width >= 2048 (got {width})")
    if width > 18432:
        from hibana.v1.models.glm54.target.kernels.indexer_streaming import select_streaming

        return select_streaming(scores, cursor=cursor)
    out = torch.empty((n, 2048), dtype=torch.int32, device=scores.device)
    block, tail, warps = triton.next_power_of_2(width), 0, 8
    # Keep the common 16K + short decode or prefill tail in registers.
    if 16384 < width <= 18432:
        block, tail = 16384, max(512, triton.next_power_of_2(width - 16384))
    _radix[(n,)](scores, out, width, scores.stride(0), cursor, block, tail, num_warps=warps, num_stages=1)
    return out
