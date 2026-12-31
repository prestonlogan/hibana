"""GB10 kernels for the GLM-5.4 DFlash2 single-block shapes.

Only the replay path invokes these. The BF16 small-KV projections and FP32
softmax remain in PyTorch to keep the eager rounding behavior.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _narrow_gemm(X, W, Y, N, M: tl.constexpr, K: tl.constexpr):
    # A single warp owns 16 output channels. Accumulate in increasing K order
    # without a split-K reduction or intermediate BF16 truncation.
    m = tl.arange(0, 16)
    n = tl.program_id(0) * 16 + tl.arange(0, 16)
    k = tl.arange(0, 256)
    accum = tl.full((16, 16), 0.0, tl.float32)
    for tile in range(K // 256):
        x = tl.load(X + (m[:, None] % M) * K + tile * 256 + k[None, :])
        w = tl.load(W + n[:, None] * K + tile * 256 + k[None, :])
        accum = tl.dot(w, tl.trans(x), accum)
    tl.store(Y + n[:, None] + m[None, :] * N, accum, m[None, :] < M)


def linear(x, weight, *, min_channels=6144):
    m, k = x.shape
    n = weight.shape[0]
    if (
        weight.shape[1] != k
        or n < min_channels
        or n % 16
        or m not in (7, 8)
        or k % 256
        or x.device != weight.device
        or x.dtype != weight.dtype
        or x.dtype != torch.bfloat16
        or not (x.is_contiguous() and weight.is_contiguous())
    ):
        return F.linear(x, weight)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _narrow_gemm[(n // 16,)](x, weight, out, n, m, k, num_warps=1, num_stages=4)
    return out


@triton.jit
def _two_tap(X, DELTA, BASE, SKIP, Y, STRIDE: tl.constexpr, ADD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cur = tl.load(X + row * 6144 + c).to(tl.float32)
    prev = tl.load(X + (row - 1) * 6144 + c, mask=row > 0, other=0).to(tl.float32)
    offsets = row * STRIDE + c // 16
    d0 = tl.load(DELTA + offsets).to(tl.float32)
    d1 = tl.load(DELTA + offsets + 384).to(tl.float32)
    b0 = tl.load(BASE + c).to(tl.float32)
    b1 = tl.load(BASE + 6144 + c).to(tl.float32)
    out = ((b0 + d0) * cur + (b1 + d1) * prev).to(tl.bfloat16)
    if ADD:
        out = out + tl.load(SKIP + row * 6144 + c)
    tl.store(Y + row * 6144 + c, out)


def conv(x, delta, base, residual=None):
    out = torch.empty_like(x)
    _two_tap[(8, 12)](
        x,
        delta,
        base,
        residual,
        out,
        delta.stride(0),
        residual is not None,
        512,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _join_kv(CACHE, SLOTS, K, V, OUT, WIDTH: tl.constexpr, HISTORY: tl.constexpr):
    # The physical ring and the assembled attention buffer both have 2,055
    # rows. Access the ring only for committed rows, in chronological order.
    row = tl.program_id(0)
    c = tl.arange(0, 1024)
    mask = c < WIDTH
    plane = (HISTORY + 8) * WIDTH
    if row < HISTORY:
        source = tl.load(SLOTS + row).to(tl.int32) * WIDTH
        k = tl.load(CACHE + source + c, mask=mask)
        v = tl.load(CACHE + plane + source + c, mask=mask)
    else:
        source = (row - HISTORY) * WIDTH
        k = tl.load(K + source + c, mask=mask)
        v = tl.load(V + source + c, mask=mask)
    tl.store(OUT + row * WIDTH + c, k, mask=mask)
    tl.store(OUT + plane + row * WIDTH + c, v, mask=mask)


def join(cache, slots, k, v):
    out = torch.empty_like(cache)
    _join_kv[(2055,)](cache, slots, k, v, out, 768, 2047, num_warps=4)
    return out.unbind(0)


@triton.jit
def _scores(S, OUT, LENGTH: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < 12 * 64 * LENGTH
    value = tl.load(S + idx, mask=mask).to(tl.float32)
    # The folded query dimension contains 8 positions with 8 GQA heads each.
    row = (idx // (LENGTH * 8)) % 8
    shifted = tl.where(idx % LENGTH < row, -float("inf"), value * 0.125)
    tl.store(OUT + idx, shifted, mask=mask)


def scores(raw):
    out = torch.empty_like(raw, dtype=torch.float32)
    _scores[(triton.cdiv(raw.numel(), 1024),)](raw, out, 2055, 1024, num_warps=4)
    return out
