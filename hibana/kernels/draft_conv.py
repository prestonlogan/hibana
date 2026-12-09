"""Fuse the draft's two-tap convolution while preserving BF16 round points."""
import torch
import triton
import triton.language as tl


@triton.jit
def _conv(X, C, Base, Y, N: tl.constexpr, H: tl.constexpr, S: tl.constexpr,
          C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
          BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = i % H
    t = i // H % S
    b = i // (H * S)
    out = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(2):
        x = tl.load(X + i - tap * H, (i < N) & (t >= tap), 0).to(tl.float32)
        base = tl.load(Base + tap * H + channel, i < N, 0).to(tl.float32)
        c = tl.load(C + b * C0 + t * C1 + tap * C2 + channel // 16 * C3,
                    i < N, 0).to(tl.float32)
        product = (base * x).to(tl.bfloat16).to(tl.float32)
        out = (out + product).to(tl.bfloat16).to(tl.float32)
        out = tl.fma(c, x, out).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, out, i < N)


def convolve_bf16(x, coefficients, base):
    x, base = x.contiguous(), base.contiguous()
    b, s, h = x.shape
    if h % 16 or coefficients.shape != (b, s, 2, h // 16) or base.numel() != 2 * h:
        raise ValueError('invalid draft convolution geometry')
    out = torch.empty_like(x)
    _conv[(triton.cdiv(x.numel(), 1024),)](x, coefficients, base, out, x.numel(), h, s,
                                          *coefficients.stride(), 1024, enable_fp_fusion=False)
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


@triton.jit
def _conv_hidden_part(X, C, Base, Res, row, pos, S: tl.constexpr, H: tl.constexpr, BW: tl.constexpr,
                      C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr):
    t = row % S
    b = row // S
    out = tl.zeros((BW,), tl.float32)
    for tap in tl.static_range(2):
        x = tl.load(X + row * H + pos - tap * H, t >= tap, 0).to(tl.float32)
        base = tl.load(Base + tap * H + pos).to(tl.float32)
        c = tl.load(C + b * C0 + t * C1 + tap * C2 + pos // 16 * C3).to(tl.float32)
        product = (base * x).to(tl.bfloat16).to(tl.float32)
        out = (out + product).to(tl.bfloat16).to(tl.float32)
        out = tl.fma(c, x, out).to(tl.bfloat16).to(tl.float32)
    res = tl.load(Res + row * H + pos).to(tl.float32)
    return (res + out.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _conv_add_rms(X, C, Base, Res, Weight, Hout, Y, S: tl.constexpr, H: tl.constexpr, BW: tl.constexpr,
                  C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                  EPS: tl.constexpr, STORE_H: tl.constexpr):
    row = tl.program_id(0)
    t = row % S
    b = row // S
    cols = tl.arange(0, H)
    out = tl.zeros((H,), tl.float32)
    for tap in tl.static_range(2):
        x = tl.load(X + row * H + cols - tap * H, t >= tap, 0).to(tl.float32)
        base = tl.load(Base + tap * H + cols).to(tl.float32)
        c = tl.load(C + b * C0 + t * C1 + tap * C2 + cols // 16 * C3).to(tl.float32)
        product = (base * x).to(tl.bfloat16).to(tl.float32)
        out = (out + product).to(tl.bfloat16).to(tl.float32)
        out = tl.fma(c, x, out).to(tl.bfloat16).to(tl.float32)
    res = tl.load(Res + row * H + cols).to(tl.float32)
    h = (res + out.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    if STORE_H:
        tl.store(Hout + row * H + cols, h)
        hf = tl.load(Hout + row * H + cols).to(tl.float32)
    else:
        hf = h.to(tl.float32)
    lanes = tl.arange(0, BW)
    acc0 = tl.zeros((BW,), tl.float32)
    acc1 = tl.zeros((BW,), tl.float32)
    acc2 = tl.zeros((BW,), tl.float32)
    acc3 = tl.zeros((BW,), tl.float32)
    for j in tl.static_range(H // (BW * 4)):
        pos = lanes * 4 + j * (BW * 4)
        x0 = _conv_hidden_part(X, C, Base, Res, row, pos, S, H, BW, C0, C1, C2, C3)
        x1 = _conv_hidden_part(X, C, Base, Res, row, pos + 1, S, H, BW, C0, C1, C2, C3)
        x2 = _conv_hidden_part(X, C, Base, Res, row, pos + 2, S, H, BW, C0, C1, C2, C3)
        x3 = _conv_hidden_part(X, C, Base, Res, row, pos + 3, S, H, BW, C0, C1, C2, C3)
        acc0 += x0 * x0
        acc1 += x1 * x1
        acc2 += x2 * x2
        acc3 += x3 * x3
    lane_sum = ((acc0 + acc1) + acc2) + acc3
    variance = _sum_down(lane_sum, BW) / H
    norm = (hf * tl.rsqrt(variance + EPS)).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(Weight + cols).to(tl.float32)
    tl.store(Y + row * H + cols, (norm * weight).to(tl.bfloat16))


def convolve_add_rms_bf16(x, coefficients, base, residual, norm_weight, eps=1e-6, store_h=True):
    """Two-tap convolution, residual add, and one BF16 RMS row in one launch."""
    x, base = x.contiguous(), base.contiguous()
    residual = residual.contiguous()
    b, s, h = x.shape
    if (h % 16 or h != triton.next_power_of_2(h) or h < 128 or residual.shape != x.shape
            or coefficients.shape != (b, s, 2, h // 16) or base.numel() != 2 * h
            or norm_weight.shape != (h,)):
        raise ValueError('invalid fused draft convolution geometry')
    hidden = torch.empty_like(x)
    norm = torch.empty_like(x)
    rows = b * s
    if rows:
        by = 1 << (min(rows, 16).bit_length() - 1)
        bw = min(h // 4, 512 // by)
        _conv_add_rms[(rows,)](x, coefficients, base, residual, norm_weight, hidden, norm,
                               s, h, bw, *coefficients.stride(), eps, store_h,
                               enable_fp_fusion=False)
    return (hidden if store_h else None), norm
