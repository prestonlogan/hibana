"""MXFP8 block-32 linear layer (`Mxfp8Linear`, K8) and Dense Clamped-ReLU^2 FFN (K12) for NemoChonk on GB10.

Format:
- `weight`: `[N, K]` `torch.float8_e4m3fn`
- `weight_scale`: `[N, K // 32]` `torch.uint8` (E8M0 exponent per 32 weights, bias=127)
- `weight_scale_swizzled`: 128x4 CUTLASS/cuBLAS swizzled `torch.float8_e8m0fnu` for `torch._scaled_mm`

Dispatch:
- `M <= 32`: vectorized CUDA small-M GEMV/GEMM (`csrc/mxfp8_small.cu`), saturating GB10 DRAM
  bandwidth across all `N`, supporting `out_dtype=bf16|fp32` and fused `clamped_relu2(16.0)` epilogue for K12.
- `M > 32`: SM121 block-scaled MXFP8 GEMM via `torch._scaled_mm` (using `flashinfer.mxfp8_quantize` or Triton),
  with Triton `tl.dot_scaled` fallback for unaligned `N`/`K`.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import functools
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hibana.engine.config import current as _current_config
from hibana.kernels.builds import load_cuda_extension


def _bf16_exact_cap(m: int) -> bool:
    """Keep BF16 activations (avoiding E4M3 quantization) through M=64 when HIBANA_STABLE_NUMERICS=1."""
    return 33 <= m <= 64 and _current_config().stable_numerics


def _small_m_gemm_chunked(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    act_relu2: bool = False,
    clamp_scale: float = 16.0,
) -> torch.Tensor:
    m = x.shape[0]
    if m <= 32:
        return _small_m_gemm(x, weight, weight_scale, out_dtype=out_dtype, act_relu2=act_relu2, clamp_scale=clamp_scale)
    parts = [
        _small_m_gemm(x[s : s + 32], weight, weight_scale, out_dtype=out_dtype, act_relu2=act_relu2, clamp_scale=clamp_scale)
        for s in range(0, m, 32)
    ]
    return torch.cat(parts, dim=0)

FP8_MAX = 448.0
_SMALL_SRC = Path(__file__).resolve().parent / "csrc" / "mxfp8_small.cu"


@functools.cache
def _small_module():
    return load_cuda_extension("hibana_mxfp8_small", _SMALL_SRC)


@functools.cache
def _sm121_device(index: int) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(index)[0] >= 12


def sm121_enabled(device: torch.device | int | None = None) -> bool:
    """True when the target (or current) CUDA device supports SM120/121 native block-32 `mma.mxf8f6f4`."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        idx = torch.cuda.current_device() if device.index is None else device.index
    else:
        idx = int(device)
    return _sm121_device(idx)


def can_sm121_mxfp8(m: int, n: int, k: int, device: torch.device | int | None = None) -> bool:
    """True when `(m, n, k)` can dispatch to our native SM120/121 MXFP8 small-M (`M <= 64`) GEMM."""
    return sm121_enabled(device) and 1 <= m <= 64 and k >= 128 and (k & 127) == 0 and n >= 32 and (n & 31) == 0


def quantize_mxfp8_linear_cuda(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized CUDA BF16 -> MXFP8 quantization with linear `[M, K // 32]` uint8 E8M0 scales."""
    x_in = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if x_in.stride(-1) != 1 or (x_in.stride(0) & 7) != 0 or (x_in.data_ptr() & 15) != 0:
        x_in = x_in.contiguous()
    xq, xs = _small_module().quant_mxfp8_linear(x_in)
    return xq, xs


def mxfp8_sm121_gemm_cuda(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    out_mode: int = 0,
    clamp_scale: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native SM120/121 block-32 MXFP8 GEMM (`M <= 64`, linear 2D scales).

    `out_mode`: 0=BF16, 1=FP32, 2=clamped_relu2->BF16, 3=fused clamped_relu2->MXFP8 (linear 2D scales).
    """
    xq_in = x_q if (x_q.stride(-1) == 1 and (x_q.stride(0) & 15) == 0 and (x_q.data_ptr() & 15) == 0) else x_q.contiguous()
    xs_u8 = x_s.view(torch.uint8)
    xs_in = xs_u8 if (xs_u8.stride(-1) == 1 and (xs_u8.stride(0) & 3) == 0 and (xs_u8.data_ptr() & 3) == 0) else xs_u8.contiguous()
    w_in = w if (w.stride(-1) == 1 and (w.stride(0) & 15) == 0 and (w.data_ptr() & 15) == 0) else w.contiguous()
    ws_u8 = w_scale.view(torch.uint8)
    ws_in = ws_u8 if (ws_u8.stride(-1) == 1 and (ws_u8.stride(0) & 3) == 0 and (ws_u8.data_ptr() & 3) == 0) else ws_u8.contiguous()
    out, out_s = _small_module().mxfp8_sm121_gemm(xq_in, xs_in, w_in, ws_in, int(out_mode), float(clamp_scale))
    return out, out_s


def mxfp8_small_m_cuda(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    act_relu2: bool = False,
    clamp_scale: float = 16.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Vectorized CUDA small-M (`M <= 32`) MXFP8 GEMV/GEMM with optional `clamped_relu2` and BF16/FP32 output."""
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported out_dtype {out_dtype!r}; expected bfloat16 or float32")
    x_in = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if x_in.stride(-1) != 1 or (x_in.stride(0) & 7) != 0 or (x_in.data_ptr() & 15) != 0:
        x_in = x_in.contiguous()
    w_in = w
    if w_in.stride(-1) != 1 or (w_in.stride(0) & 15) != 0 or (w_in.data_ptr() & 15) != 0:
        w_in = w_in.contiguous()
    ws_u8 = w_scale.view(torch.uint8)
    ws_in = ws_u8 if (ws_u8.stride(-1) == 1 and (ws_u8.stride(0) & 3) == 0 and (ws_u8.data_ptr() & 3) == 0) else ws_u8.contiguous()
    return _small_module().mxfp8_small_m(
        x_in, w_in, ws_in, bool(act_relu2), float(clamp_scale), out_dtype == torch.float32
    )


def e8m0_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 E8M0 exponents (`0..254`) to FP32 powers of two (`0` -> `0.0` or `2^-127`)."""
    # Standard OCP MXFP8: exp=0 -> 2^-127 (treat 0 as 0.0 when weights are zero; shift matches checkpoint loader)
    return (scale_u8.to(torch.int32) << 23).view(torch.float32)


def swizzle_e8m0_128x4(scales: torch.Tensor) -> torch.Tensor:
    """Swizzle linear `[M, K // 32]` uint8 E8M0 scales into SM120/SM121 128x4 layout for `torch._scaled_mm`."""
    rows, groups = scales.shape
    mp = ((rows + 127) // 128) * 128
    gp = ((groups + 3) // 4) * 4
    if rows != mp or groups != gp:
        padded = scales.new_zeros((mp, gp))
        padded[:rows, :groups] = scales
        scales = padded
    return (
        scales.reshape(mp // 128, 4, 32, gp // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
        .view(torch.float8_e8m0fnu)
    )


@triton.jit
def _quantize_mxfp8_kernel(
    X, Q, S, M, K: tl.constexpr, stride_x, stride_q, stride_s,
    BLOCK_R: tl.constexpr, BLOCK_G: tl.constexpr,
):
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R
    g0 = tl.program_id(1) * BLOCK_G
    rows = r0 + tl.arange(0, BLOCK_R)
    grps = g0 + tl.arange(0, BLOCK_G)
    valid_r = rows < M
    valid_g = grps < (K // 32)
    offs = grps[None, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    x = tl.load(
        X + rows[:, None, None] * stride_x + offs,
        mask=(valid_r[:, None] & valid_g[None, :])[:, :, None],
        other=0.0,
    ).to(tl.float32)
    raw = tl.max(tl.abs(x), 2) * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = tl.where(raw == 0.0, 0, tl.minimum(exp + round_up.to(tl.int32), 254))
    e8m0 = tl.where(valid_r[:, None], e8m0, 0)
    inv = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    q = tl.minimum(tl.maximum(x * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(
        Q + rows[:, None, None] * stride_q + offs,
        q,
        mask=(valid_r[:, None] & valid_g[None, :])[:, :, None],
    )
    tl.store(S + rows[:, None] * stride_s + grps[None, :], e8m0.to(tl.uint8), mask=valid_r[:, None] & valid_g[None, :])


def quantize_mxfp8(x: torch.Tensor, *, swizzled: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16/FP32 tensor to MXFP8 (`float8_e4m3fn` `[M, K]`, E8M0 scales).

    When `swizzled=True`, returns 128x4 swizzled `torch.float8_e8m0fnu` scales for `torch._scaled_mm`.
    When `swizzled=False`, returns linear `[M, K // 32]` `torch.uint8` E8M0 exponents.
    """
    m, k = x.shape
    assert k % 32 == 0, f"K={k} must be divisible by 32"
    n_groups = k // 32
    if swizzled:
        import flashinfer

        q, s = flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=True)
        return q, s.view(torch.float8_e8m0fnu)
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, n_groups), dtype=torch.uint8, device=x.device)
    if m > 0:
        block_r = 4 if m >= 4 else 1
        block_g = min(16 if block_r == 4 else 32, triton.next_power_of_2(n_groups))
        _quantize_mxfp8_kernel[(triton.cdiv(m, block_r), triton.cdiv(n_groups, block_g))](
            x, q, s, m, K=k, stride_x=x.stride(0), stride_q=q.stride(0), stride_s=s.stride(0),
            BLOCK_R=block_r, BLOCK_G=block_g, num_warps=4, enable_fp_fusion=False,
        )
    return q, s


@triton.jit
def _clamped_relu2_kernel(X, Out, n_elems, clamp_scale, inv_clamp_scale, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    clamped = (clamp_scale * libdevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, clamped)
    tl.store(Out + offs, (r * r).to(Out.dtype.element_ty), mask=mask)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Apply `relu((clamp_scale * tanh(x.float() / clamp_scale)).to(x.dtype)).square()`."""
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n > 0:
        _clamped_relu2_kernel[(triton.cdiv(n, 1024),)](
            x_c, out, n, float(clamp_scale), 1.0 / float(clamp_scale), BLOCK=1024, num_warps=4,
        )
    return out.view_as(x) if x.is_contiguous() else out


@triton.jit
def _clamped_relu2_mxfp8_kernel(
    X, Q, S, M, K: tl.constexpr, stride_x, stride_q, stride_s,
    clamp_scale, inv_clamp_scale, BLOCK_G: tl.constexpr, SWIZZLE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g0 = tl.program_id(1) * BLOCK_G
    grps = g0 + tl.arange(0, BLOCK_G)
    valid_row = row < M
    valid_g = grps < (K // 32)
    offs = grps[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + row * stride_x + offs, mask=(valid_row & valid_g)[:, None], other=0.0).to(tl.float32)
    clamped = (clamp_scale * libdevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, clamped)
    act = (r * r).to(tl.bfloat16).to(tl.float32)
    raw = tl.max(tl.abs(act), 1) * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = tl.where(raw == 0.0, 0, tl.minimum(exp + round_up.to(tl.int32), 254))
    e8m0 = tl.where(valid_row, e8m0, 0)
    inv = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    q = tl.minimum(tl.maximum(act * inv[:, None], -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(Q + row * stride_q + offs, q, mask=(valid_row & valid_g)[:, None])
    if SWIZZLE:
        sf_offs = (
            (grps % 4)
            + (grps // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * (K // 32)
        )
        tl.store(S + sf_offs, e8m0.to(tl.uint8), mask=valid_g)
    else:
        tl.store(S + row * stride_s + grps, e8m0.to(tl.uint8), mask=valid_row & valid_g)


def clamped_relu2_mxfp8(
    x: torch.Tensor, clamp_scale: float = 16.0, *, swizzled: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `clamped_relu2(x, clamp_scale)` + MXFP8 block-32 quantization in one memory pass."""
    m, k = x.shape
    assert k % 32 == 0 and (not swizzled or (k // 32) % 4 == 0)
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    if swizzled:
        mp = ((m + 127) // 128) * 128
        s = torch.empty((mp * (k // 32),), dtype=torch.uint8, device=x.device)
        grid_m = mp
    else:
        s = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
        grid_m = m
    if m > 0:
        block_g = min(32, triton.next_power_of_2(k // 32))
        _clamped_relu2_mxfp8_kernel[(grid_m, triton.cdiv(k // 32, block_g))](
            x, q, s, m, K=k, stride_x=x.stride(0), stride_q=q.stride(0),
            stride_s=0 if swizzled else s.stride(0),
            clamp_scale=float(clamp_scale), inv_clamp_scale=1.0 / float(clamp_scale),
            BLOCK_G=block_g, SWIZZLE=swizzled, num_warps=4, enable_fp_fusion=False,
        )
    return q, s.view(torch.float8_e8m0fnu) if swizzled else s


@triton.jit
def _mxfp8_bf16_small_m_dot_kernel(
    X, W, WS, Y,
    stride_x, stride_w, stride_ws, stride_y,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ACT_RELU2: tl.constexpr, CLAMP_SCALE: tl.constexpr, OUT_FP32: tl.constexpr = False,
):
    n0 = tl.program_id(0).to(tl.int64) * BN
    m0 = tl.program_id(1).to(tl.int64) * BM
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        gs = k0 // 32 + tl.arange(0, BK // 32)
        km = ks < K
        gm = gs < (K // 32)
        xb = tl.load(X + rm[:, None] * stride_x + ks[None, :], mask=mmask[:, None] & km[None, :], other=0.0).to(tl.float32)
        xg = tl.reshape(xb, (BM, BK // 32, 32))
        raw = tl.max(tl.abs(xg), 2) * (1.0 / 448.0)
        bits = raw.to(tl.int32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
        a_s = tl.where(raw == 0.0, 0, tl.minimum(exp + round_up.to(tl.int32), 254))
        inv = tl.where(a_s == 0, 0.0, ((254 - a_s) << 23).to(tl.float32, bitcast=True))
        a_q = tl.minimum(tl.maximum(xg * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        a_q = tl.reshape(a_q, (BM, BK))
        w = tl.load(W + rn[None, :] * stride_w + ks[:, None], mask=nmask[None, :] & km[:, None], other=0.0)
        w_s = tl.load(WS + rn[:, None] * stride_ws + gs[None, :], mask=nmask[:, None] & gm[None, :], other=127)
        acc = tl.dot_scaled(a_q, a_s.to(tl.uint8), "e4m3", w, w_s, "e4m3", acc)
    if ACT_RELU2:
        acc = acc.to(tl.bfloat16).to(tl.float32)
        clamped = (CLAMP_SCALE * libdevice.tanh(acc * (1.0 / CLAMP_SCALE))).to(tl.bfloat16).to(tl.float32)
        r = tl.maximum(0.0, clamped)
        acc = r * r
    tl.store(
        Y + rm[:, None] * stride_y + rn[None, :],
        acc if OUT_FP32 else acc.to(tl.bfloat16),
        mask=mmask[:, None] & nmask[None, :],
    )


def _small_m_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    act_relu2: bool = False,
    clamp_scale: float = 16.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x.device)
    if x.is_cuda and m <= 32 and k % 32 == 0 and out_dtype in (torch.bfloat16, torch.float32):
        return mxfp8_small_m_cuda(
            x, w, w_scale, act_relu2=act_relu2, clamp_scale=clamp_scale, out_dtype=out_dtype
        )
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    bk = min(256, max(128, triton.next_power_of_2(k)))
    if n <= 1024 and n >= 16:
        bn = 16
    else:
        bn = 64 if n >= 64 else max(16, triton.next_power_of_2(n))
    _mxfp8_bf16_small_m_dot_kernel[(triton.cdiv(n, bn), triton.cdiv(m, 16))](
        x, w, w_scale, out,
        x.stride(0), w.stride(0), w_scale.stride(0), out.stride(0),
        m, N=n, K=k, BM=16, BN=bn, BK=bk,
        ACT_RELU2=act_relu2, CLAMP_SCALE=float(clamp_scale),
        OUT_FP32=(out_dtype == torch.float32),
        num_warps=4, num_stages=2, enable_fp_fusion=False,
    )
    return out


@dataclass
class Mxfp8Linear:
    """MXFP8 block-32 weight linear layer implementing `hibana.weights.linear.Linear`."""

    weight: torch.Tensor  # [N, K] float8_e4m3fn
    weight_scale: torch.Tensor  # [N, K // 32] uint8 (E8M0 exponents)
    weight_scale_swizzled: torch.Tensor | None = None  # 128x4 float8_e8m0fnu for torch._scaled_mm
    w3: object = None

    def __post_init__(self):
        if self.weight.is_cuda and self.weight_scale_swizzled is None:
            if self.out_features % 128 == 0 and (self.in_features // 32) % 4 == 0:
                self.weight_scale_swizzled = swizzle_e8m0_128x4(self.weight_scale)

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def bytes(self) -> int:
        base = (
            self.weight.numel()
            + self.weight_scale.numel()
            + (self.weight_scale_swizzled.numel() if self.weight_scale_swizzled is not None else 0)
        )
        return base + (self.w3.bytes if self.w3 is not None else 0)

    def dequantize(self) -> torch.Tensor:
        """Dequantize `[N, K]` weights to FP32."""
        n, k = self.weight.shape
        s_f32 = e8m0_to_f32(self.weight_scale)
        return (self.weight.float().view(n, k // 32, 32) * s_f32[..., None]).reshape(n, k)

    @classmethod
    def from_bf16(
        cls,
        weight: torch.Tensor,
        qscale_weight: torch.Tensor | None = None,
    ) -> "Mxfp8Linear":
        """Construct `Mxfp8Linear` from BF16 `weight [N, K]` and optional checkpoint `qscale_weight [N, K//32]`."""
        n, k = weight.shape
        assert k % 32 == 0, f"in_features={k} must be divisible by 32"
        if qscale_weight is None:
            qweight, e8m0 = quantize_mxfp8(weight.contiguous(), swizzled=False)
            return cls(weight=qweight, weight_scale=e8m0)
        if qscale_weight.dtype == torch.uint8:
            e8m0 = qscale_weight.contiguous()
            scale_f32 = e8m0_to_f32(e8m0)
        else:
            scale_f32 = qscale_weight.float().contiguous()
            e8m0 = ((scale_f32.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        safe_scale = torch.where(scale_f32 > 0, scale_f32, 1.0)
        scaled = torch.where(
            (scale_f32 > 0)[..., None],
            weight.float().view(n, k // 32, 32) / safe_scale[..., None],
            0.0,
        ).reshape(n, k)
        qweight = scaled.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return cls(weight=qweight, weight_scale=e8m0)

    @classmethod
    def fuse(cls, linears: Sequence["Mxfp8Linear"]) -> "Mxfp8Linear":
        """Fuse multiple `Mxfp8Linear` layers sharing `in_features` by zero-pad row concatenation."""
        items = list(linears)
        if not items:
            raise ValueError("Mxfp8Linear.fuse requires at least one linear")
        k = items[0].in_features
        dev = items[0].weight.device
        for lin in items[1:]:
            if lin.in_features != k:
                raise ValueError(f"Mxfp8Linear.fuse in_features mismatch: {lin.in_features} != {k}")
            if lin.weight.device != dev:
                raise ValueError(f"Mxfp8Linear.fuse device mismatch: {lin.weight.device} != {dev}")
        weight = torch.cat([lin.weight for lin in items], dim=0)
        weight_scale = torch.cat([lin.weight_scale for lin in items], dim=0)
        return cls(weight=weight, weight_scale=weight_scale)

    def slice(self, start: int, end: int) -> "Mxfp8Linear":
        """Return a zero-copy row-slice `[start:end]` view sharing weight & scale storage."""
        if not (0 <= start <= end <= self.out_features):
            raise IndexError(f"slice [{start}:{end}] out of range for out_features={self.out_features}")
        w = self.weight[start:end]
        ws = self.weight_scale[start:end]
        wss = None
        if (
            self.weight_scale_swizzled is not None
            and start % 128 == 0
            and (end - start) % 128 == 0
            and (self.in_features // 32) % 4 == 0
        ):
            gp = self.in_features // 32
            wss = self.weight_scale_swizzled[start * gp : end * gp]
        return Mxfp8Linear(weight=w, weight_scale=ws, weight_scale_swizzled=wss)

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Run MXFP8 GEMM on pre-quantized activations `(x_q, x_s)` (linear 2D scales on SM120/121 for `M <= 64`,
        or 128x4 swizzled 1D scales via `torch._scaled_mm`)."""
        if out_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported out_dtype {out_dtype!r}; expected bfloat16 or float32")
        if x_q.shape[0] == 0:
            return torch.empty((0, self.out_features), dtype=out_dtype, device=x_q.device)
        if x_s.ndim == 2:
            if x_q.is_cuda and can_sm121_mxfp8(x_q.shape[0], self.out_features, self.in_features, x_q.device):
                out, _ = mxfp8_sm121_gemm_cuda(
                    x_q, x_s, self.weight, self.weight_scale,
                    out_mode=(1 if out_dtype == torch.float32 else 0),
                )
                return out
            x_s = swizzle_e8m0_128x4(x_s.view(torch.uint8))
        scale_b = self.weight_scale_swizzled
        if scale_b is None:
            scale_b = swizzle_e8m0_128x4(self.weight_scale)
            if not (x_q.is_cuda and torch.cuda.is_current_stream_capturing()):
                self.weight_scale_swizzled = scale_b
        return torch._scaled_mm(
            x_q,
            self.weight.T,
            scale_a=x_s.view(torch.float8_e8m0fnu),
            scale_b=scale_b,
            out_dtype=out_dtype,
        )

    def forward_quantized_relu2_mxfp8(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        clamp_scale: float = 16.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused MXFP8 GEMM + `clamped_relu2` -> MXFP8 output (linear 2D scales on SM120/121 `M <= 64`)."""
        if x_q.shape[0] == 0:
            q0 = torch.empty((0, self.out_features), dtype=torch.float8_e4m3fn, device=x_q.device)
            if x_s.ndim == 2:
                return q0, torch.empty((0, self.out_features // 32), dtype=torch.uint8, device=x_q.device)
            return q0, torch.empty((0,), dtype=torch.float8_e8m0fnu, device=x_q.device)
        if x_s.ndim == 2 and x_q.is_cuda and can_sm121_mxfp8(x_q.shape[0], self.out_features, self.in_features, x_q.device):
            return mxfp8_sm121_gemm_cuda(
                x_q, x_s, self.weight, self.weight_scale, out_mode=3, clamp_scale=clamp_scale
            )
        h = self.forward_quantized(x_q, x_s)
        return clamped_relu2_mxfp8(h, clamp_scale=clamp_scale, swizzled=True)

    def forward_relu2(self, x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
        """Linear projection followed by fused `clamped_relu2(clamp_scale)` (K12)."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        m, k = x2.shape
        if not x2.is_cuda or k < 128 or self.out_features < 16:
            return clamped_relu2(self(x), clamp_scale)
        if m <= 32 or _bf16_exact_cap(m):
            return _small_m_gemm_chunked(x2, self.weight, self.weight_scale, act_relu2=True, clamp_scale=clamp_scale).view(
                *lead, self.out_features
            )
        if m <= 64 and can_sm121_mxfp8(m, self.out_features, k, x2.device) and x2.dtype == torch.bfloat16:
            x_q, x_s = quantize_mxfp8_linear_cuda(x2)
            out, _ = mxfp8_sm121_gemm_cuda(
                x_q, x_s, self.weight, self.weight_scale, out_mode=2, clamp_scale=clamp_scale
            )
            return out.view(*lead, self.out_features)
        return clamped_relu2(self(x2), clamp_scale).view(*lead, self.out_features)

    def __call__(
        self,
        x: torch.Tensor,
        prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if out_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported out_dtype {out_dtype!r}; expected bfloat16 or float32")
        if prequantized is not None:
            x_q, x_s = prequantized
            lead = x_q.shape[:-1]
            if x_q.numel() == 0:
                return torch.empty((*lead, self.out_features), dtype=out_dtype, device=x_q.device)
            x_s2 = x_s.reshape(-1, x_s.shape[-1]) if x_s.ndim > 2 else x_s
            return self.forward_quantized(
                x_q.reshape(-1, x_q.shape[-1]), x_s2, out_dtype=out_dtype
            ).view(*lead, self.out_features)

        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        m, k = x2.shape
        if self.w3 is not None:
            from hibana.kernels import ops, w3

            # the narrow kernel's rows, the limit NemoChonk's explicit 3-bit calls use, so one layer never mixes formats
            if x2.dtype == torch.bfloat16 and ops.w3_decode(self, m, w3.NARROW_ROWS):
                y = w3.w3_linear(x2, self.w3).view(*lead, self.out_features)
                return y if out_dtype == torch.bfloat16 else y.to(out_dtype)
        if m == 0:
            return torch.empty((*lead, self.out_features), dtype=out_dtype, device=x.device)
        if not x2.is_cuda or k < 128 or self.out_features < 16:
            return (x2.float() @ self.dequantize().T).to(out_dtype).view(*lead, self.out_features)
        if m <= 32 or _bf16_exact_cap(m):
            return _small_m_gemm_chunked(x2, self.weight, self.weight_scale, out_dtype=out_dtype).view(
                *lead, self.out_features
            )
        if m <= 64 and can_sm121_mxfp8(m, self.out_features, k, x2.device) and x2.dtype == torch.bfloat16:
            x_q, x_s = quantize_mxfp8_linear_cuda(x2)
            return self.forward_quantized(x_q, x_s, out_dtype=out_dtype).view(*lead, self.out_features)
        if self.out_features % 128 == 0 and (k // 32) % 4 == 0:
            x_q, x_s = quantize_mxfp8(x2, swizzled=True)
            return self.forward_quantized(x_q, x_s, out_dtype=out_dtype).view(*lead, self.out_features)
        return _small_m_gemm(x2, self.weight, self.weight_scale, out_dtype=out_dtype).view(
            *lead, self.out_features
        )


def dense_clamped_relu2_ffn(
    x: torch.Tensor, w1: Mxfp8Linear, w2: Mxfp8Linear, clamp_scale: float = 16.0
) -> torch.Tensor:
    """Dense Clamped-ReLU^2 FFN (K12): `w2(clamped_relu2(w1(x), clamp_scale))`."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    if m == 0:
        return torch.empty((*lead, w2.out_features), dtype=torch.bfloat16, device=x.device)
    if _bf16_exact_cap(m):
        h = w1.forward_relu2(x2, clamp_scale=clamp_scale)
        return w2(h).view(*lead, w2.out_features)
    if (
        x2.is_cuda and 33 <= m <= 64 and x2.dtype == torch.bfloat16
        and can_sm121_mxfp8(m, w1.out_features, w1.in_features, x2.device)
        and can_sm121_mxfp8(m, w2.out_features, w2.in_features, x2.device)
    ):
        x_q, x_s = quantize_mxfp8_linear_cuda(x2)
        hq, hs = w1.forward_quantized_relu2_mxfp8(x_q, x_s, clamp_scale=clamp_scale)
        return w2.forward_quantized(hq, hs).view(*lead, w2.out_features)
    if x2.is_cuda and m > 32 and w2.out_features % 128 == 0 and (w2.in_features // 32) % 4 == 0:
        h = w1(x2)
        hq, hs = clamped_relu2_mxfp8(h, clamp_scale=clamp_scale, swizzled=True)
        return w2.forward_quantized(hq, hs).view(*lead, w2.out_features)
    h = w1.forward_relu2(x2, clamp_scale=clamp_scale)
    return w2(h).view(*lead, w2.out_features)
