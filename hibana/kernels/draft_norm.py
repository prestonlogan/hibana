"""Fuse draft RMS pointwise work while retaining PyTorch's mean reduction.

N is a runtime argument: at batch > 1 the accepted-row feedback changes it every round, and as a constexpr every new
count would compile (or reload) the kernels on the round's critical path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _square(X, Y, N, D: tl.constexpr, H: tl.constexpr,
            X0: tl.constexpr, X1: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // D
    x = tl.load(X + row // H * X0 + row % H * X1 + i % D, i < N, 0).to(tl.float32)
    tl.store(Y + i, x * x, i < N)


@triton.jit
def _finish(X, Variance, Weight, Y, N, D: tl.constexpr, H: tl.constexpr,
            X0: tl.constexpr, X1: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // D
    x = tl.load(X + row // H * X0 + row % H * X1 + i % D, i < N, 0).to(tl.float32)
    variance = tl.load(Variance + row, i < N, 0)
    weight = tl.load(Weight + i % D, i < N, 0).to(tl.float32)
    norm = (x * tl.rsqrt(variance + EPS)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, norm * weight, i < N)


def rms_bf16(x, weight, eps=1e-6):
    """Preserve the BF16 cast before weight multiplication and FP32 mean order.

    The K half of a fused KV projection has gaps between tokens. Address it
    directly when producing the contiguous squared input to torch.mean.
    """
    if (x.ndim not in (2, 3) or x.dtype != torch.bfloat16 or x.stride(-1) != 1
            or weight.shape != (x.shape[-1],) or weight.dtype != x.dtype or not weight.is_contiguous()):
        raise ValueError('invalid BF16 draft RMS geometry')
    heads = x.shape[1] if x.ndim == 3 else 1
    stride_head = x.stride(1) if x.ndim == 3 else 0
    squares = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(x.numel(), 1024),)
    _square[grid](x, squares, x.numel(), x.shape[-1], heads, x.stride(0), stride_head,
                  1024, enable_fp_fusion=False)
    variance = squares.mean(-1, keepdim=True)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _finish[grid](x, variance, weight, out, x.numel(), x.shape[-1], heads,
                  x.stride(0), stride_head, eps, 1024, enable_fp_fusion=False)
    return out

@triton.jit
def _sum_down(v, BW: tl.constexpr):
    if BW >= 512:
        v = tl.sum(tl.reshape(v, (2, 256)), axis=0)
    if BW >= 256:
        v = tl.sum(tl.reshape(v, (2, 128)), axis=0)
    if BW >= 128:
        v = tl.sum(tl.reshape(v, (2, 64)), axis=0)
    if BW >= 64:
        v = tl.sum(tl.reshape(v, (2, 32)), axis=0)
    v = tl.sum(tl.reshape(v, (2, 16)), axis=0)
    v = tl.sum(tl.reshape(v, (2, 8)), axis=0)
    v = tl.sum(tl.reshape(v, (2, 4)), axis=0)
    v = tl.sum(tl.reshape(v, (2, 2)), axis=0)
    return tl.sum(v, axis=0)


def _reduce_bw(rows: int, d: int) -> int:
    by = 1 << (min(max(rows, 1), 16).bit_length() - 1)
    return min(d // 4, 512 // by)


@triton.jit
def _rms_row(X, Weight, Y, Rows, D: tl.constexpr, H: tl.constexpr, BW: tl.constexpr,
             X0: tl.constexpr, X1: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    logical = row // H
    head = row % H
    cols = tl.arange(0, D)
    base = X + logical * X0 + head * X1
    x = tl.load(base + cols, row < Rows, 0).to(tl.float32)
    lanes = tl.arange(0, BW)
    acc0 = tl.zeros((BW,), tl.float32)
    acc1 = tl.zeros((BW,), tl.float32)
    acc2 = tl.zeros((BW,), tl.float32)
    acc3 = tl.zeros((BW,), tl.float32)
    for j in tl.static_range(D // (BW * 4)):
        idx = lanes * 4 + j * (BW * 4)
        x0 = tl.load(base + idx, row < Rows, 0).to(tl.float32)
        x1 = tl.load(base + idx + 1, row < Rows, 0).to(tl.float32)
        x2 = tl.load(base + idx + 2, row < Rows, 0).to(tl.float32)
        x3 = tl.load(base + idx + 3, row < Rows, 0).to(tl.float32)
        acc0 += x0 * x0
        acc1 += x1 * x1
        acc2 += x2 * x2
        acc3 += x3 * x3
    lane_sum = ((acc0 + acc1) + acc2) + acc3
    variance = _sum_down(lane_sum, BW) / D
    norm = (x * tl.rsqrt(variance + EPS)).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(Weight + cols).to(tl.float32)
    out = (norm * weight).to(tl.bfloat16)
    tl.store(Y + row * D + cols, out, row < Rows)


def rms_bf16_fast(x, weight, eps=1e-6):
    """One BF16 RMS kernel per row, matching PyTorch mean reduction order bit-for-bit."""
    if (x.ndim not in (2, 3) or x.dtype != torch.bfloat16 or x.stride(-1) != 1
            or weight.shape != (x.shape[-1],) or weight.dtype != x.dtype or not weight.is_contiguous()):
        raise ValueError('invalid BF16 draft RMS geometry')
    d = x.shape[-1]
    if d != triton.next_power_of_2(d) or d < 128:
        raise ValueError('fast draft RMS requires a power-of-two width >= 128')
    heads = x.shape[1] if x.ndim == 3 else 1
    stride_head = x.stride(1) if x.ndim == 3 else 0
    rows = x.numel() // d
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        bw = _reduce_bw(rows, d)
        _rms_row[(rows,)](x, weight, out, rows, d, heads, bw, x.stride(0), stride_head, eps,
                          enable_fp_fusion=False)
    return out
