"""GB10 TP4 dense and shared experts, preserving the aligned BF16 path."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _silu_product(gate, up):
    # Round after each linear, after SiLU and after the product.
    g = gate.to(tl.bfloat16).to(tl.float32)
    u = up.to(tl.bfloat16)
    s = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16)
    return s * u


@triton.jit(do_not_specialize=["M"])
def _gate_up(
    X,
    GATE,
    UP,
    DST,
    M,
    N: tl.constexpr,
    XR: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    split = pid % SPLITS
    col = pid // SPLITS * 16 + tl.arange(0, 16)
    lane = tl.arange(0, 16)
    row = tl.minimum(lane % 8, M - 1)
    k = split * (6144 // SPLITS) + tl.arange(0, BK)
    gate = tl.full((16, 16), 0.0, tl.float32)
    up = tl.full((16, 16), 0.0, tl.float32)
    for tile in range(6144 // (SPLITS * BK)):
        d = tile * BK + k
        x = tl.load(X + row[:, None] * XR + d[None, :])
        offsets = col[:, None] * 6144 + d[None, :]
        gate = tl.dot(tl.load(GATE + offsets), tl.trans(x), gate)
        up = tl.dot(tl.load(UP + offsets), tl.trans(x), up)
    out = DST + col[:, None] + lane[None, :] * N
    if SPLITS == 1:
        tl.store(out, _silu_product(gate, up), lane[None, :] < M)
    else:
        out += split * 2 * 8 * N
        tl.store(out, gate, lane[None, :] < M)
        tl.store(out + 8 * N, up, lane[None, :] < M)


@triton.jit(do_not_specialize=["M"])
def _combine(PART, HIDDEN, M):
    # cuBLAS on the tested stack computes 16 contiguous 384-channel
    # partials for [8,6144] x [512,6144]^T, then adds them in order.
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    row = tl.arange(0, 8)
    idx = row[:, None] * 512 + col[None, :]
    mask = row[:, None] < M
    gate = tl.full((8, 64), 0.0, tl.float32)
    up = tl.full((8, 64), 0.0, tl.float32)
    for s in tl.static_range(16):
        ptr = PART + s * 2 * 4096 + idx
        gate += tl.load(ptr, mask, other=0.0)
        up += tl.load(ptr + 4096, mask, other=0.0)
    tl.store(HIDDEN + idx, _silu_product(gate, up), mask)


@triton.jit(do_not_specialize=["M"])
def _down(HIDDEN, DOWN, ROUTED, OUT, M, K: tl.constexpr, ADD: tl.constexpr):
    col = tl.program_id(0) * 16 + tl.arange(0, 16)
    lane = tl.arange(0, 16)
    row = tl.minimum(lane % 8, M - 1)
    acc = tl.full((16, 16), 0.0, tl.float32)
    for tile in range(K // 256):
        d = tile * 256 + tl.arange(0, 256)
        h = tl.load(HIDDEN + row[:, None] * K + d[None, :])
        w = tl.load(DOWN + col[:, None] * K + d[None, :])
        acc = tl.dot(w, tl.trans(h), acc)
    y = acc.to(tl.bfloat16)
    idx = col[:, None] + lane[None, :] * 6144
    mask = lane[None, :] < M
    if ADD:
        y += tl.load(ROUTED + idx, mask, other=0.0)
    tl.store(OUT + idx, y, mask)


def forward(x, gate, up, down, routed=None):
    """Execute one rank's partial MLP before the usual BF16 all-reduce."""
    n = len(gate)
    m = len(x)
    if (
        not 1 <= m <= 8
        or x.shape != (m, 6144)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or n not in (512, 3072)
        or gate.shape != (n, 6144)
        or up.shape != gate.shape
        or down.shape != (6144, n)
        or (routed is not None and routed.shape != x.shape)
        or any(
            t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
            for t in (gate, up, down, routed)
            if t is not None
        )
    ):
        raise ValueError("Expected a contiguous BF16 TP4 dense or shared MLP and one to eight input rows")
    split = 16 if n == 512 else 1
    hidden = x.new_empty(m, n)
    dst = x.new_empty((split, 2, 8, n), dtype=torch.float32) if split > 1 else hidden
    _gate_up[(n // 16 * split,)](
        x,
        gate,
        up,
        dst,
        m,
        n,
        x.stride(0),
        128 if split > 1 else 256,
        split,
        num_warps=1,
        num_stages=4 if split > 1 else 5,
        enable_fp_fusion=False,
    )
    if split > 1:
        _combine[(8,)](dst, hidden, m, num_warps=2, enable_fp_fusion=False)
    out = x.new_empty(m, 6144)
    _down[(384,)](
        hidden,
        down,
        routed if routed is not None else out,
        out,
        m,
        n,
        routed is not None,
        num_warps=1,
        num_stages=2 if split > 1 else 4,
    )
    return out
