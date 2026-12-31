"""Two-pass MLA with an explicit BF16 softmax output.

Read KV by index in both products. A single softmax covers both banks.
Keep the inner reduction dimensions in ascending order to match eager BMM.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl


# A scalar position crosses a 16-token boundary during decode. Its alignment
# has no bearing on any vector load. Keep the same binary across that boundary.
@triton.jit(do_not_specialize_on_alignment=["START"])
def _score(
    Q,
    KV,
    INDEX,
    START,
    OUT,
    H: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    DEVICE_START: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    DENSE: tl.constexpr,
    TRIM: tl.constexpr,
):
    row = tl.program_id(2)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    p = (tl.load(START) if DEVICE_START else START) + row
    dst = OUT + (row * H + h[:, None]) * STRIDE + col[None, :]
    if TRIM:
        # Keep the entire 2048-column softmax and its reduction order, but
        # don't issue tensor-core work for a tile with no visible keys.
        if tl.program_id(0) * BN > p:
            tl.store(dst, tl.full((BH, BN), -float("inf"), tl.float32))
            return
    idx = col if DENSE else tl.load(INDEX + row * K + col)
    valid = (idx >= 0) & (idx <= p)
    idx = tl.where(valid, idx, 0)
    q = Q + (row * H + h[:, None]) * 576
    k = KV + idx[:, None] * 576
    score = tl.zeros((BH, BN), dtype=tl.float32)
    for j in tl.static_range(4):
        c = j * 128 + tl.arange(0, 128)
        query = tl.load(q + c[None, :])
        key = tl.load(k + c[None, :])
        score = tl.dot(query, tl.trans(key), score)
    c = 512 + tl.arange(0, 64)
    query = tl.load(q + c[None, :])
    key = tl.load(k + c[None, :])
    score = tl.dot(query, tl.trans(key), score)
    tl.store(dst, tl.where(valid[None, :], score * 0.0625, -float("inf")))


@triton.jit(do_not_specialize_on_alignment=["START"])
def _window_scores(Q, CUR, START, SCORES, DEVICE_START: tl.constexpr, RING: tl.constexpr):
    """Match the two alternating 16-channel products of the aligned cuBLAS BMM."""
    row = tl.program_id(1)
    head = tl.arange(0, 16)
    col = tl.program_id(0) * 16 + tl.arange(0, 16)
    pos = (tl.load(START) if DEVICE_START else START) + row + col - 127
    slot = tl.maximum(0, pos)
    if RING > 0:
        slot = slot % RING
    q = Q + (row * 16 + head[:, None]) * 576
    k = CUR + slot[:, None] * 576
    even = tl.zeros((16, 16), dtype=tl.float32)
    odd = tl.zeros((16, 16), dtype=tl.float32)
    # Load each alternating group in just three tiles per accumulator.
    lane = tl.arange(0, 128)
    for j in tl.static_range(2):
        c = j * 256 + lane // 16 * 32 + lane % 16
        even = tl.dot(tl.load(q + c[None, :]), tl.trans(tl.load(k + c[None, :])), even)
        odd = tl.dot(tl.load(q + 16 + c[None, :]), tl.trans(tl.load(k + 16 + c[None, :])), odd)
    tail = tl.arange(0, 32)
    c = 512 + tail // 16 * 32 + tail % 16
    even = tl.dot(tl.load(q + c[None, :]), tl.trans(tl.load(k + c[None, :])), even)
    odd = tl.dot(tl.load(q + 16 + c[None, :]), tl.trans(tl.load(k + 16 + c[None, :])), odd)
    dst = SCORES + (row * 16 + head[:, None]) * 2176 + 2048 + col[None, :]
    tl.store(dst, tl.where(pos[None, :] >= 0, (even + odd) * 0.0625, -float("inf")))


@triton.jit(do_not_specialize_on_alignment=["START"])
def _apply(
    P,
    KV,
    CUR,
    INDEX,
    START,
    OUT,
    H: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    DEVICE_START: tl.constexpr,
    RING: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    DENSE: tl.constexpr,
    TRIM: tl.constexpr,
):
    row = tl.program_id(2)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    c = tl.program_id(0) * BD + tl.arange(0, BD)
    p = (tl.load(START) if DEVICE_START else START) + row
    pr = P + (row * H + h[:, None]) * STRIDE
    out = tl.zeros((BH, BD), tl.float32)
    # Softmax(-inf) is exactly zero. Skip trailing all-zero probability
    # tiles while preserving the order of every contributing dot product.
    stop = tl.minimum(K, (p // BN + 1) * BN) if TRIM else K
    for j in tl.range(0, stop, BN):
        col = j + tl.arange(0, BN)
        index = col if DENSE else tl.load(INDEX + row * K + col)
        w = tl.load(pr + col[None, :])
        idx = tl.where((index >= 0) & (index <= p), index, 0)
        v = tl.load(KV + idx[:, None] * 576 + c[None, :])
        out = tl.dot(w, v, out)
    if STRIDE > K:
        for j in tl.static_range(0, 128, BN):
            col = j + tl.arange(0, BN)
            w = tl.load(pr + K + col[None, :])
            idx = tl.maximum(p - 127 + col, 0)
            if RING > 0:
                idx = idx % RING
            v = tl.load(CUR + idx[:, None] * 576 + c[None, :])
            out = tl.dot(w, v, out)
    tl.store(OUT + (row * H + h[:, None]) * 512 + c[None, :], out)


@lru_cache(maxsize=12)
def _offsets(n, device):
    return torch.arange(n, device=device, dtype=torch.int32)[:, None] + torch.arange(
        -127, 1, device=device, dtype=torch.int32
    )


def ordered_mla(
    q,
    prefix,
    current,
    indices,
    start,
    *,
    config=None,
    fixed_window=False,
    trim_dense=False,
    fuse_window=False,
):
    n, h, d = q.shape
    if d != 576 or h != 16 or not 1 <= n <= 8 or q.dtype != torch.bfloat16 or not q.is_contiguous():
        raise ValueError("Expected contiguous BF16 [R,H,576] queries")
    if not prefix.is_contiguous() or (current is not None and not current.is_contiguous()):
        raise ValueError("Expected contiguous compressed KV")
    dense = indices is None
    if dense and not isinstance(start, torch.Tensor) and start + n > 2048:
        raise ValueError("Expected sparse indices beyond the 2048-key prefix")
    if not dense and (
        indices.shape != (n, 2048) or indices.dtype != torch.int32 or not indices.is_contiguous()
    ):
        raise ValueError("Expected contiguous int32 top-2048 rows")
    dynamic = isinstance(start, torch.Tensor)
    k = 2048
    stride = k + (128 if current is not None else 0)
    ring = len(current) if current is not None and len(current) < len(prefix) else 0
    if config is None:
        config = (16, 16, 1, 16, 128, 64, 2, 2)
    bh, bn, w, ah, an, ad, aw, stages = config
    scores = torch.empty((n, h, stride), dtype=torch.float32, device=q.device)
    _score[(k // bn, h // bh, n)](
        q,
        prefix,
        q if dense else indices,
        start,
        scores,
        h,
        k,
        stride,
        dynamic,
        bh,
        bn,
        dense,
        dense and trim_dense,
        num_warps=w,
        num_stages=1,
    )
    if current is not None and fuse_window and fixed_window:
        _window_scores[(8, n)](q, current, start, scores, dynamic, ring, num_warps=1, num_stages=1)
    elif current is not None:
        # For the 128-key window cuBLAS uses a different accumulation order.
        # Keep that much smaller product on its original path.
        window = _offsets(n, q.device) + start
        slots = window.clamp_min(0)
        if ring:
            slots.remainder_(ring)
        values = current.index_select(0, slots.flatten()).view(n, 128, d)
        if fixed_window and n < 8:
            # cuBLAS switches algorithms at small batch counts. Keep the
            # same inner products as an eight-row verification block.
            pad = (0, 0, 0, 0, 0, 8 - n)
            q8 = torch.nn.functional.pad(q, pad)
            values8 = torch.nn.functional.pad(values, pad)
            local = torch.bmm(q8, values8.transpose(1, 2), out_dtype=torch.float32)[:n]
        else:
            local = torch.bmm(q, values.transpose(1, 2), out_dtype=torch.float32)
        local.mul_(0.0625).masked_fill_(window[:, None, :] < 0, -float("inf"))
        scores[:, :, k:].copy_(local)
    probs = scores.softmax(-1).bfloat16()
    out = torch.empty((n, h, 512), dtype=q.dtype, device=q.device)
    _apply[(512 // ad, h // ah, n)](
        probs,
        prefix,
        current if current is not None else prefix,
        q if dense else indices,
        start,
        out,
        h,
        k,
        stride,
        dynamic,
        ring,
        ah,
        an,
        ad,
        dense,
        dense and trim_dense,
        num_warps=aw,
        num_stages=stages,
    )
    return out
