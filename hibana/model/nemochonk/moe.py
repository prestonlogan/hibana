"""Clamped ReLU^2 dense FFN and latent shortcut MXFP4 MoE for NemoChonk-Nano."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice as tldevice

from hibana.engine.config import current
from hibana.model.nemochonk.linear import Bf16Linear, MxFp8Linear, fourbit_enabled
from hibana.model.nemotron.norm import RMSNorm

_INT64_MIN = tl.constexpr(-(2**63))


@triton.jit
def _clamped_relu2_kernel(x_ptr, out_ptr, numel, scale, inv_scale, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    c = (scale * tldevice.tanh(x * inv_scale)).to(out_ptr.dtype.element_ty).to(tl.float32)
    r = tl.maximum(0.0, c)
    tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    flat = x.contiguous()
    out = torch.empty_like(flat)
    n = flat.numel()
    if n == 0:
        return out
    if flat.is_cuda and flat.dtype == torch.bfloat16 and (n % 8 == 0):
        from hibana.kernels import nemochonk_ops
        return nemochonk_ops.clamped_relu2(flat, clamp_scale)
    _clamped_relu2_kernel[(triton.cdiv(n, 1024),)](flat, out, n, clamp_scale, 1.0 / clamp_scale, BLOCK=1024, num_warps=4)
    return out


# Batches up to this many rows keep the older kernels, so short prompts and all writing are bit-identical with the
# tensor-core prompt kernels on or off.
TENSOR_CORE_MIN_ROWS = 256


class ClampedReLU2MLP:
    """Dense non-gated FFN (layers 0, 1, 38, 39) or shared expert (28 MoE layers): MXFP8 w1 -> clamped_relu2 -> MXFP8 w2."""

    def __init__(self, w, prefix: str, device: torch.device, clamp_scale: float = 16.0):
        self.clamp_scale = clamp_scale
        # 4-bit candidates: shared w1 ("shared") and dense FFN w1/w2 ("ffn"); shared w2 always stays MXFP8.
        fam = "shared" if ".shared_experts" in prefix else "ffn"
        self.w1 = MxFp8Linear.load(w, [f"{prefix}.w1"], device, fourbit=fourbit_enabled(prefix, fam))
        self.w2 = MxFp8Linear.load(w, [f"{prefix}.w2"], device, fourbit=fam == "ffn" and fourbit_enabled(prefix, "ffn"))
        if self.w2.in_features == 4096 and os.environ.get("HIBANA_NEMOCHONK_CUDA_MXFP8", "1") == "1":
            if (fam == "shared"
                    and os.environ.get("HIBANA_NEMOCHONK_SHARED_W2_DENSE6", "1") == "1"
                    and self.w2.p6 is not None):
                self.w2.qweight = None
                self.w2.scale = None
            else:
                self.w2.enable_sparse_col()

    @property
    def bytes(self) -> int:
        return self.w1.bytes + self.w2.bytes

    def linears(self, prefix: str):
        yield f"{prefix}.w1", self.w1
        yield f"{prefix}.w2", self.w2

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.w1, "forward_relu2"):
            return self.w2(self.w1.forward_relu2(x, self.clamp_scale))
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


@triton.jit
def _sigmoid_bias_topk_kernel(
    logits_ptr, bias_ptr, topk_weights_ptr, topk_ids_ptr,
    logits_stride, routed_scale,
    NUM_EXPERTS: tl.constexpr, TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr, BITONIC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    w_sel = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
    w_sel = tl.where(k_mask, tl.sigmoid(w_sel), 0.0)
    w_sel = (w_sel / tl.sum(w_sel, axis=0)) * routed_scale
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, w_sel, mask=k_mask)


def sigmoid_bias_topk(logits: torch.Tensor, bias: torch.Tensor, topk: int, routed_scale: float):
    m, e = logits.shape
    topk_weights = torch.empty((m, topk), dtype=torch.float32, device=logits.device)
    topk_ids = torch.empty((m, topk), dtype=torch.int32, device=logits.device)
    if m > 0:
        bitonic, warps = (True, 4) if m <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(m,)](
            logits, bias, topk_weights, topk_ids, logits.stride(0), routed_scale,
            NUM_EXPERTS=e, TOPK=topk, BLOCK_E=triton.next_power_of_2(e),
            BLOCK_K=max(triton.next_power_of_2(topk), 2), BITONIC=bitonic, num_warps=warps,
        )
    return topk_weights, topk_ids


@triton.jit
def _e2m1x2(codes):
    """Unpack uint8 E2M1x2 bytes into (even_fp16, odd_fp16) using SM12x hardware cvt.rn.f16x2.e2m1x2."""
    return tl.inline_asm_elementwise(
        """{
        .reg .b8 b0, b1, b2, b3;
        .reg .b32 r0, r1, r2, r3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 r0, b0;
        cvt.rn.f16x2.e2m1x2 r1, b1;
        cvt.rn.f16x2.e2m1x2 r2, b2;
        cvt.rn.f16x2.e2m1x2 r3, b3;
        prmt.b32 $0, r0, r1, 0x5410;
        prmt.b32 $1, r2, r3, 0x5410;
        prmt.b32 $2, r0, r1, 0x7632;
        prmt.b32 $3, r2, r3, 0x7632;
        }""",
        "=r,=r,=r,=r,r", [codes], dtype=(tl.float16, tl.float16), is_pure=True, pack=4,
    )


@triton.jit
def _mxfp4_pair_gemv_kernel(
    x_ptr, ids_ptr, weights_ptr, w_ptr, s_ptr, out_ptr,
    sx_m, sw_e, sw_n, ss_e, ss_n, so_m,
    K_HALF: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
    APPLY_ACT: tl.constexpr, APPLY_WEIGHT: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
):
    """Per-(token, k) MXFP4 GEMV: out[pair, n] = act(x[src] @ dequant(W[e, n, :]).T) * weight.
    When APPLY_ACT=True (up proj): src = pair // TOPK, applies clamped_relu2(CLAMP_SCALE).
    When APPLY_ACT=False (down proj): src = pair, scales by topk_weights[pair] if APPLY_WEIGHT."""
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(ids_ptr + pair).to(tl.int64)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    if e < 0:
        tl.store(out_ptr + pair * so_m + offs_n, 0.0, mask=mask_n)
        return

    src_row = pair // TOPK if APPLY_ACT else pair
    x_row = x_ptr + src_row * sx_m
    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    offs_kh = tl.arange(0, BLOCK_KH)  # packed byte indices (each byte = 2 cols)
    GROUPS_PER_BLK: tl.constexpr = BLOCK_KH // 16  # 16 bytes = 32 elements = 1 UE8M0 scale
    offs_g = tl.arange(0, GROUPS_PER_BLK)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        x_even = tl.load(x_row + 2 * kh).to(tl.float32)
        x_odd = tl.load(x_row + 2 * kh + 1).to(tl.float32)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf = (sf_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)  # [BLOCK_N, GROUPS_PER_BLK]
        w_even, w_odd = _e2m1x2(codes)  # [BLOCK_N, BLOCK_KH] fp16
        w_even_f = tl.reshape(tl.reshape(w_even.to(tl.float32), (BLOCK_N, GROUPS_PER_BLK, 16)) * sf[:, :, None], (BLOCK_N, BLOCK_KH))
        w_odd_f = tl.reshape(tl.reshape(w_odd.to(tl.float32), (BLOCK_N, GROUPS_PER_BLK, 16)) * sf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc += tl.sum(w_even_f * x_even[None, :] + w_odd_f * x_odd[None, :], axis=1)

    if APPLY_ACT:
        c = (CLAMP_SCALE * tldevice.tanh(acc * (1.0 / CLAMP_SCALE))).to(out_ptr.dtype.element_ty).to(tl.float32)
        r = tl.maximum(0.0, c)
        acc = r * r
    if APPLY_WEIGHT:
        wt = tl.load(weights_ptr + pair).to(tl.float32)
        acc = acc * wt
    tl.store(out_ptr + pair * so_m + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)



@triton.jit
def _dequant_mxfp4_kernel(w_ptr, s_ptr, out_ptr, sw_n, ss_n, so_n, N, K_HALF: tl.constexpr, BLOCK_N: tl.constexpr):
    n0 = tl.program_id(0).to(tl.int64) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, K_HALF)
    GROUPS: tl.constexpr = K_HALF // 16
    offs_g = tl.arange(0, GROUPS)
    codes = tl.load(w_ptr + offs_n[:, None] * sw_n + offs_kh[None, :], mask=mask_n[:, None], other=0)
    sf_u8 = tl.load(s_ptr + offs_n[:, None] * ss_n + offs_g[None, :], mask=mask_n[:, None], other=0)
    sf = (sf_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    w_even, w_odd = _e2m1x2(codes)
    even_f = tl.reshape(tl.reshape(w_even.to(tl.float32), (BLOCK_N, GROUPS, 16)) * sf[:, :, None], (BLOCK_N, K_HALF))
    odd_f = tl.reshape(tl.reshape(w_odd.to(tl.float32), (BLOCK_N, GROUPS, 16)) * sf[:, :, None], (BLOCK_N, K_HALF))
    tl.store(out_ptr + offs_n[:, None] * so_n + (2 * offs_kh)[None, :], even_f.to(out_ptr.dtype.element_ty), mask=mask_n[:, None])
    tl.store(out_ptr + offs_n[:, None] * so_n + (2 * offs_kh + 1)[None, :], odd_f.to(out_ptr.dtype.element_ty), mask=mask_n[:, None])


def dequant_mxfp4(w: torch.Tensor, s: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    n, k_half = w.shape
    out = torch.empty((n, k_half * 2), dtype=dtype, device=w.device)
    if k_half <= 2048:
        # Power-of-2 tile for K_HALF (384 -> tile by 128, 2048 -> tile by 256)
        tile = 128 if k_half == 384 else 256
        for k0 in range(0, k_half, tile):
            sub_w = w[:, k0:k0 + tile]
            sub_s = s[:, k0 // 16:(k0 + tile) // 16]
            sub_o = out[:, 2 * k0:2 * (k0 + tile)]
            _dequant_mxfp4_kernel[(triton.cdiv(n, 32),)](
                sub_w, sub_s, sub_o, sub_w.stride(0), sub_s.stride(0), sub_o.stride(0), n, K_HALF=tile, BLOCK_N=32, num_warps=4,
            )
    return out



@triton.jit
def _bf16_router_fp32_kernel(
    x_ptr, w_ptr, out_ptr,
    sx_m, sw_n, so_m,
    N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Read BF16 router weight [N, K] (half the bytes of FP32) and output exact FP32 logits [M, N]."""
    m = tl.program_id(0).to(tl.int64)
    n0 = tl.program_id(1).to(tl.int64) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        xv = tl.load(x_ptr + m * sx_m + k0 + offs_k).to(tl.float32)
        wv = tl.load(w_ptr + offs_n[:, None] * sw_n + (k0 + offs_k)[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(out_ptr + m * so_m + offs_n, acc, mask=mask_n)


@triton.jit
def _bf16_router_tc_kernel(
    x_ptr, w_ptr, out_ptr, sx_m, sw_n, so_m, M,
    N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Router logits for many rows on tensor cores: BF16 inputs, FP32 sums and output (no BF16 rounding of the logits)."""
    offs_m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(x_ptr + offs_m[:, None] * sx_m + (k0 + offs_k)[None, :], mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * sw_n + (k0 + offs_k)[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :], acc, mask=mask_m[:, None])


def router_logits_tc(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    m, (n, k) = x.shape[0], w.shape
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _bf16_router_tc_kernel[(triton.cdiv(m, 128), n // 64)](
        x, w, out, x.stride(0), w.stride(0), out.stride(0), m, N=n, K=k, BLOCK_M=128, BLOCK_N=64, BLOCK_K=64,
        num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _mxfp4_grouped_up_kernel(
    xe_ptr, xo_ptr, src_idx_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    w_ptr, s_ptr, out_e_ptr, out_o_ptr,
    sx_m, sw_e, sw_n, ss_e, ss_n, so_m,
    K_HALF: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
):
    """Coalesced grouped MXFP4 up-projection writing sorted inter_even/inter_odd directly (zero copy)."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    src_rows = tl.load(src_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, BLOCK_KH)
    GROUPS: tl.constexpr = BLOCK_KH // 16
    offs_g = tl.arange(0, GROUPS)

    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        xe = tl.load(xe_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        xo = tl.load(xo_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf_bf = (sf_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        we_b = tl.reshape(tl.reshape(we.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        wo_b = tl.reshape(tl.reshape(wo.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc = tl.dot(xe, tl.trans(we_b), acc)
        acc = tl.dot(xo, tl.trans(wo_b), acc)

    acc_bf = acc.to(tl.bfloat16).to(tl.float32)
    c = (CLAMP_SCALE * tldevice.tanh(acc_bf * (1.0 / CLAMP_SCALE))).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, c)
    act = (r * r).to(tl.bfloat16)
    # Split [BLOCK_M, BLOCK_N] into even/odd columns and store directly in sorted order `pos`
    act_e, act_o = tl.split(tl.reshape(act, (BLOCK_M, BLOCK_N // 2, 2)))
    offs_nh = n_blk * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    mask_nh = offs_nh < (N // 2)
    tl.store(out_e_ptr + pos[:, None] * so_m + offs_nh[None, :], act_e, mask=mask_m[:, None] & mask_nh[None, :])
    tl.store(out_o_ptr + pos[:, None] * so_m + offs_nh[None, :], act_o, mask=mask_m[:, None] & mask_nh[None, :])


@triton.jit
def _mxfp4_grouped_down_kernel(
    ie_ptr, io_ptr, dst_idx_ptr, weight_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    w_ptr, s_ptr, out_ptr,
    si_m, sw_e, sw_n, ss_e, ss_n, so_m,
    K_HALF: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
):
    """Coalesced grouped MXFP4 down-projection reading sorted inter_even/inter_odd sequentially."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    dst_rows = tl.load(dst_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, BLOCK_KH)
    GROUPS: tl.constexpr = BLOCK_KH // 16
    offs_g = tl.arange(0, GROUPS)

    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        ie = tl.load(ie_ptr + pos[:, None] * si_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        io = tl.load(io_ptr + pos[:, None] * si_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf_bf = (sf_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        we_b = tl.reshape(tl.reshape(we.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        wo_b = tl.reshape(tl.reshape(wo.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc = tl.dot(ie, tl.trans(we_b), acc)
        acc = tl.dot(io, tl.trans(wo_b), acc)

    wt = tl.load(weight_ptr + dst_rows, mask=mask_m, other=0.0).to(tl.float32)
    acc = acc * wt[:, None]
    tl.store(out_ptr + dst_rows[:, None] * so_m + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])



@triton.jit
def _mxfp4_grouped_up_flat_kernel(
    xe_ptr, xo_ptr, src_idx_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    w_ptr, s_ptr, out_ptr,
    sx_m, sw_e, sw_n, ss_e, ss_n, so_m,
    K_HALF: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
):
    """Coalesced grouped MXFP4 up-projection writing sorted flat inter[pos, N] directly."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    src_rows = tl.load(src_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, BLOCK_KH)
    GROUPS: tl.constexpr = BLOCK_KH // 16
    offs_g = tl.arange(0, GROUPS)

    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        xe = tl.load(xe_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        xo = tl.load(xo_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf_bf = (sf_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        we_b = tl.reshape(tl.reshape(we.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        wo_b = tl.reshape(tl.reshape(wo.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc = tl.dot(xe, tl.trans(we_b), acc)
        acc = tl.dot(xo, tl.trans(wo_b), acc)

    acc_bf = acc.to(tl.bfloat16).to(tl.float32)
    c = (CLAMP_SCALE * tldevice.tanh(acc_bf * (1.0 / CLAMP_SCALE))).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, c)
    act = (r * r).to(tl.bfloat16)
    tl.store(out_ptr + pos[:, None] * so_m + offs_n[None, :], act, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _mxfp4_grouped_up_mxfp8_kernel(
    xe_ptr, xo_ptr, src_idx_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    w_ptr, s_ptr, hq_ptr, hs_ptr,
    sx_m, sw_e, sw_n, ss_e, ss_n, sh_m, shs_m,
    K_HALF: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
):
    """Coalesced grouped MXFP4 up-projection with fused clamped_relu2 + inline MXFP8 (E4M3+UE8M0/32) output."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    src_rows = tl.load(src_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, BLOCK_KH)
    GROUPS: tl.constexpr = BLOCK_KH // 16
    offs_g = tl.arange(0, GROUPS)

    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        xe = tl.load(xe_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        xo = tl.load(xo_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf_bf = (sf_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        we_b = tl.reshape(tl.reshape(we.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        wo_b = tl.reshape(tl.reshape(wo.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc = tl.dot(xe, tl.trans(we_b), acc)
        acc = tl.dot(xo, tl.trans(wo_b), acc)

    acc_bf = acc.to(tl.bfloat16).to(tl.float32)
    c = (CLAMP_SCALE * tldevice.tanh(acc_bf * (1.0 / CLAMP_SCALE))).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, c)
    act = (r * r).to(tl.bfloat16).to(tl.float32)

    act_g = tl.reshape(act, (BLOCK_M, BLOCK_N // 32, 32))
    raw = tl.max(tl.abs(act_g), 2) * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = tl.where(raw == 0.0, 0, tl.minimum(exp + round_up.to(tl.int32), 254))
    inv = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    hq = tl.minimum(tl.maximum(act_g * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    hq = tl.reshape(hq, (BLOCK_M, BLOCK_N))

    tl.store(hq_ptr + pos[:, None] * sh_m + offs_n[None, :], hq, mask=mask_m[:, None] & mask_n[None, :])
    g_out = n_blk * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
    tl.store(hs_ptr + pos[:, None] * shs_m + g_out[None, :], e8m0.to(tl.uint8), mask=mask_m[:, None] & (g_out[None, :] < (N // 32)))


@triton.jit
def _mxfp4_grouped_down_col_dotscaled_kernel(
    hq_ptr, hs_ptr, dst_idx_ptr, weight_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    wc_ptr, sc_ptr, out_ptr,
    sh_m, shs_m, sw_e, sw_k, ss_e, ss_g, so_m,
    K: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """SM121 hardware W4A8 tl.dot_scaled down-projection operating directly on w2_col [E, K, N/2] + s2_col [E, K/32, N]."""
    n_blk = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    dst_rows = tl.load(dst_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    n0 = n_blk * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_n2 = (n0 // 2) + tl.arange(0, BLOCK_N // 2)
    mask_n = offs_n < N
    mask_n2 = offs_n2 < (N // 2)

    w_base = wc_ptr + e * sw_e
    s_base = sc_ptr + e * ss_e
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        offs_g = (k0 // 32) + tl.arange(0, BLOCK_K // 32)
        a = tl.load(hq_ptr + pos[:, None] * sh_m + offs_k[None, :], mask=mask_m[:, None], other=0.0)
        a_s = tl.load(hs_ptr + pos[:, None] * shs_m + offs_g[None, :], mask=mask_m[:, None], other=127)

        w_raw = tl.load(w_base + offs_k[:, None] * sw_k + offs_n2[None, :], mask=mask_n2[None, :], other=0)
        w_pair = tl.reshape(w_raw, (BLOCK_K // 2, 2, BLOCK_N // 2))
        w_even_k, w_odd_k = tl.split(tl.permute(w_pair, (0, 2, 1)))
        b_even_n = (w_even_k & 0x0F) | ((w_odd_k & 0x0F) << 4)
        b_odd_n = (w_even_k >> 4) | (w_odd_k & 0xF0)
        b_kpacked = tl.interleave(b_even_n, b_odd_n)

        w_s_kn = tl.load(s_base + offs_g[:, None] * ss_g + offs_n[None, :], mask=mask_n[None, :], other=127)
        w_s = tl.trans(w_s_kn)
        acc = tl.dot_scaled(a, a_s, "e4m3", b_kpacked, w_s, "e2m1", acc)

    wt = tl.load(weight_ptr + dst_rows, mask=mask_m, other=0.0).to(tl.float32)
    acc = acc * wt[:, None]
    tl.store(out_ptr + dst_rows[:, None] * so_m + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _mxfp4_grouped_down_col_kernel(
    inter_ptr, dst_idx_ptr, weight_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    wc_ptr, sc_ptr, out_ptr,
    si_m, sw_e, sw_k, ss_e, ss_g, so_m,
    K: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Coalesced grouped MXFP4 down-projection using column-major w2_col [E, K, N/2] + s2_col [E, K/32, N]."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    dst_rows = tl.load(dst_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    BN_HALF: tl.constexpr = BLOCK_N // 2
    offs_nh = n_blk * BN_HALF + tl.arange(0, BN_HALF)
    mask_nh = offs_nh < (N // 2)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    GROUPS: tl.constexpr = BLOCK_K // 32
    offs_g = tl.arange(0, GROUPS)

    wc_base = wc_ptr + e * sw_e
    sc_base = sc_ptr + e * ss_e
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        x_t = tl.load(inter_ptr + pos[:, None] * si_m + kk[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(wc_base + kk[:, None] * sw_k + offs_nh[None, :], mask=mask_nh[None, :], other=0)
        g_idx = (k0 // 32) + offs_g
        s_u8 = tl.load(sc_base + g_idx[:, None] * ss_g + offs_n[None, :], mask=mask_n[None, :], other=0)
        sf_bf = (s_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        w_full = tl.reshape(tl.join(we.to(tl.bfloat16), wo.to(tl.bfloat16)), (BLOCK_K, BLOCK_N))
        w_b = tl.reshape(tl.reshape(w_full, (GROUPS, 32, BLOCK_N)) * sf_bf[:, None, :], (BLOCK_K, BLOCK_N))
        acc = tl.dot(x_t, w_b, acc)

    wt = tl.load(weight_ptr + dst_rows, mask=mask_m, other=0.0).to(tl.float32)
    acc = acc * wt[:, None]
    tl.store(out_ptr + dst_rows[:, None] * so_m + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


class MxFp4Experts:
    """512 packed MXFP4 routed experts (E2M1 + UE8M0/32) with clamped_relu2(16.0)."""

    def __init__(self, w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor,
                 clamp_scale: float = 16.0):
        self.w1, self.s1 = w1.contiguous(), s1.contiguous()  # [E, I, L/2], [E, I, L/32]
        self.num_experts, self.inter, self.latent = w1.shape[0], w1.shape[1], w1.shape[2] * 2
        self.clamp_scale = float(clamp_scale)
        self.use_cuda_moe = os.environ.get('HIBANA_NEMOCHONK_CUDA_MOE', '0') == '1'
        cfg = current()
        self.use_down_smem = cfg.nemochonk_moe_down_smem
        self.use_down_smem_reduce = cfg.nemochonk_moe_down_smem_reduce
        self.w4a8_prefill = os.environ.get('HIBANA_NEMOCHONK_W4A8_PREFILL', '0') == '1'
        self.use_sparse_w2 = (os.environ.get('HIBANA_NEMOCHONK_SPARSE_W2', '1') == '1'
                              and w2.is_cuda and self.latent % 2 == 0 and self.inter % 32 == 0)
        if self.use_sparse_w2:
            from hibana.kernels import mxfp4_moe
            self.w2_col, self.s2_col = mxfp4_moe.transpose_w2_col(w2, s2)
            self.w2, self.s2 = None, None
        else:
            self.w2, self.s2 = w2.contiguous(), s2.contiguous()  # [E, L, I/2], [E, L, I/32]
            self.w2_col, self.s2_col = None, None

    @property
    def bytes(self) -> int:
        return self.w1.numel() + self.s1.numel() + (self.w2_col.numel() + self.s2_col.numel() if self.use_sparse_w2 else self.w2.numel() + self.s2.numel())

    def __call__(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        """x: BF16 [M, L], topk_ids: int32 [M, K], topk_weights: fp32 [M, K] -> BF16 [M, L]."""
        m, topk = topk_ids.shape
        if m == 0:
            return torch.empty((0, self.latent), dtype=x.dtype, device=x.device)
        small_cap = 64 if (self.use_cuda_moe and self.use_sparse_w2) else 32
        if m > small_cap and not torch.cuda.is_current_stream_capturing():
            return self._prefill_grouped(x, topk_ids, topk_weights)
        if self.use_cuda_moe and m <= small_cap:
            from hibana.kernels import mxfp4_moe
            if self.use_sparse_w2:
                return mxfp4_moe.run_small_sparse(
                    x, topk_ids, topk_weights, self.w1, self.s1, self.w2_col, self.s2_col,
                    self.clamp_scale, use_smem=self.use_down_smem, use_smem_reduce=self.use_down_smem_reduce,
                )
            return mxfp4_moe.run_small(x, topk_ids, topk_weights, self.w1, self.s1, self.w2, self.s2, self.clamp_scale)
        x = x.contiguous()
        flat_ids = topk_ids.reshape(-1).contiguous()
        flat_w = topk_weights.reshape(-1).contiguous()
        pairs = m * topk

        # Up projection: [M, L] -> [M*K, I] with fused clamped_relu2
        inter = torch.empty((pairs, self.inter), dtype=x.dtype, device=x.device)
        block_n1 = 64
        _mxfp4_pair_gemv_kernel[(pairs, triton.cdiv(self.inter, block_n1))](
            x, flat_ids, flat_w, self.w1, self.s1, inter,
            x.stride(0), self.w1.stride(0), self.w1.stride(1), self.s1.stride(0), self.s1.stride(1), inter.stride(0),
            K_HALF=self.latent // 2, N=self.inter, TOPK=topk,
            BLOCK_N=block_n1, BLOCK_KH=128,
            APPLY_ACT=True, APPLY_WEIGHT=False, CLAMP_SCALE=self.clamp_scale,
            num_warps=4,
        )

        # Down projection: [M*K, I] -> [M*K, L] scaled by topk_weights, then deterministic sum over K
        pair_out = torch.empty((pairs, self.latent), dtype=x.dtype, device=x.device)
        block_n2 = 32
        _mxfp4_pair_gemv_kernel[(pairs, triton.cdiv(self.latent, block_n2))](
            inter, flat_ids, flat_w, self.w2, self.s2, pair_out,
            inter.stride(0), self.w2.stride(0), self.w2.stride(1), self.s2.stride(0), self.s2.stride(1), pair_out.stride(0),
            K_HALF=self.inter // 2, N=self.latent, TOPK=topk,
            BLOCK_N=block_n2, BLOCK_KH=256,
            APPLY_ACT=False, APPLY_WEIGHT=True, CLAMP_SCALE=self.clamp_scale,
            num_warps=4,
        )
        return pair_out.view(m, topk, self.latent).float().sum(dim=1).to(x.dtype)



    def _prefill_grouped(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        """Single-launch Triton grouped MXFP4 tensor-core GEMM across all active experts."""
        from hibana.kernels import mxfp4_moe
        m, topk = topk_ids.shape
        device = x.device
        x = x.contiguous()
        flat_ids = topk_ids.reshape(-1)
        flat_w = topk_weights.reshape(-1).contiguous()
        order = torch.argsort(flat_ids)
        sorted_ids = flat_ids[order]
        neg_cnt = int((sorted_ids < 0).sum().item())
        if neg_cnt:
            order = order[neg_cnt:]
            sorted_ids = sorted_ids[neg_cnt:]
        total_pairs = order.numel()
        if total_pairs == 0:
            return torch.zeros((m, self.latent), dtype=x.dtype, device=device)

        counts = torch.bincount(sorted_ids, minlength=self.num_experts)
        starts = torch.zeros(self.num_experts + 1, dtype=torch.int32, device=device)
        starts[1:] = counts.cumsum(0, dtype=torch.int32)
        tensor_core = (self.w4a8_prefill and self.use_sparse_w2 and m > TENSOR_CORE_MIN_ROWS and x.is_cuda and x.dtype == torch.bfloat16
                       and self.inter % 256 == 0 and self.latent % 256 == 0)
        block_m = mxfp4_moe.PREFILL_ROWS if tensor_core else 16 if m <= 256 else 32
        block_n = 64 if m <= 256 else 128
        stages = 2 if m <= 256 else 3
        n_tiles = ((counts + block_m - 1) // block_m).to(torch.int64)
        total_tiles = int(n_tiles.sum().item())
        tile_expert = torch.repeat_interleave(
            torch.arange(self.num_experts, dtype=torch.int32, device=device), n_tiles, output_size=total_tiles
        )
        tile_offsets = torch.zeros(self.num_experts, dtype=torch.int32, device=device)
        if self.num_experts > 1:
            tile_offsets[1:] = n_tiles[:-1].cumsum(0, dtype=torch.int32)
        local_tile = torch.arange(total_tiles, dtype=torch.int32, device=device) - tile_offsets[tile_expert]
        tile_start = starts[tile_expert] + local_tile * block_m
        tile_len = (starts[tile_expert + 1] - tile_start).clamp(max=block_m)

        pair_idx = order.to(torch.int32).contiguous()
        tok_idx = (order // topk).to(torch.int32).contiguous()
        pairs_total = m * topk
        if tensor_core:
            if os.environ.get("HIBANA_NEMOCHONK_W4A8_UP_BF16", "1") == "1":
                bm_u = 32
                nt_u = ((counts + bm_u - 1) // bm_u).to(torch.int64)
                tt_u = int(nt_u.sum().item())
                te_u = torch.repeat_interleave(
                    torch.arange(self.num_experts, dtype=torch.int32, device=device), nt_u, output_size=tt_u
                )
                to_u = torch.zeros(self.num_experts, dtype=torch.int32, device=device)
                if self.num_experts > 1:
                    to_u[1:] = nt_u[:-1].cumsum(0, dtype=torch.int32)
                lt_u = torch.arange(tt_u, dtype=torch.int32, device=device) - to_u[te_u]
                ts_u = (starts[te_u] + lt_u * bm_u).to(torch.int32)
                tl_u = (starts[te_u + 1] - ts_u).clamp(max=bm_u).to(torch.int32)
                x_even = x[:, 0::2].contiguous()
                x_odd = x[:, 1::2].contiguous()
                hq = torch.empty((total_pairs, self.inter), dtype=torch.float8_e4m3fn, device=device)
                hs = torch.empty((total_pairs, self.inter // 32), dtype=torch.uint8, device=device)
                _mxfp4_grouped_up_mxfp8_kernel[(tt_u, triton.cdiv(self.inter, 256))](
                    x_even, x_odd, tok_idx,
                    te_u, ts_u, tl_u,
                    self.w1, self.s1, hq, hs,
                    x_even.stride(0), self.w1.stride(0), self.w1.stride(1), self.s1.stride(0), self.s1.stride(1),
                    hq.stride(0), hs.stride(0),
                    K_HALF=self.latent // 2, N=self.inter,
                    BLOCK_M=bm_u, BLOCK_N=256, BLOCK_KH=64,
                    CLAMP_SCALE=self.clamp_scale,
                    num_warps=4, num_stages=3,
                )
                return mxfp4_moe.prefill_module().down_and_combine(
                    hq, hs, topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(), pair_idx,
                    tile_expert, tile_start.to(torch.int32), tile_len.to(torch.int32),
                    self.w2_col, self.s2_col,
                )
            return mxfp4_moe.prefill_module().grouped_moe(
                x, topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(), tok_idx, pair_idx,
                tile_expert, tile_start.to(torch.int32), tile_len.to(torch.int32),
                self.w1, self.s1, self.w2_col, self.s2_col, self.clamp_scale,
            )

        x_even = x[:, 0::2].contiguous()
        x_odd = x[:, 1::2].contiguous()
        if self.use_sparse_w2:
            if m > 256 and self.inter % 128 == 0 and self.latent % 256 == 0:
                hq = torch.empty((total_pairs, self.inter), dtype=torch.float8_e4m3fn, device=device)
                hs = torch.empty((total_pairs, self.inter // 32), dtype=torch.uint8, device=device)
                _mxfp4_grouped_up_mxfp8_kernel[(total_tiles, triton.cdiv(self.inter, 256))](
                    x_even, x_odd, tok_idx,
                    tile_expert, tile_start, tile_len,
                    self.w1, self.s1, hq, hs,
                    x_even.stride(0), self.w1.stride(0), self.w1.stride(1), self.s1.stride(0), self.s1.stride(1),
                    hq.stride(0), hs.stride(0),
                    K_HALF=self.latent // 2, N=self.inter,
                    BLOCK_M=block_m, BLOCK_N=256, BLOCK_KH=64,
                    CLAMP_SCALE=self.clamp_scale,
                    num_warps=4, num_stages=stages,
                )
                pair_out = (torch.zeros if neg_cnt else torch.empty)((pairs_total, self.latent), dtype=torch.float32, device=device)
                bn_down = 256
                _mxfp4_grouped_down_col_dotscaled_kernel[(triton.cdiv(self.latent, bn_down), total_tiles)](
                    hq, hs, pair_idx, flat_w,
                    tile_expert, tile_start, tile_len,
                    self.w2_col, self.s2_col, pair_out,
                    hq.stride(0), hs.stride(0),
                    self.w2_col.stride(0), self.w2_col.stride(1), self.s2_col.stride(0), self.s2_col.stride(1),
                    pair_out.stride(0),
                    K=self.inter, N=self.latent,
                    BLOCK_M=block_m, BLOCK_N=bn_down, BLOCK_K=64,
                    num_warps=4, num_stages=4,
                )
            else:
                inter = torch.empty((total_pairs, self.inter), dtype=x.dtype, device=device)
                _mxfp4_grouped_up_flat_kernel[(total_tiles, triton.cdiv(self.inter, block_n))](
                    x_even, x_odd, tok_idx,
                    tile_expert, tile_start, tile_len,
                    self.w1, self.s1, inter,
                    x_even.stride(0), self.w1.stride(0), self.w1.stride(1), self.s1.stride(0), self.s1.stride(1), inter.stride(0),
                    K_HALF=self.latent // 2, N=self.inter,
                    BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_KH=64,
                    CLAMP_SCALE=self.clamp_scale,
                    num_warps=4, num_stages=stages,
                )
                pair_out = (torch.zeros if neg_cnt else torch.empty)((pairs_total, self.latent), dtype=torch.float32, device=device)
                _mxfp4_grouped_down_col_kernel[(total_tiles, triton.cdiv(self.latent, block_n))](
                    inter, pair_idx, flat_w,
                    tile_expert, tile_start, tile_len,
                    self.w2_col, self.s2_col, pair_out,
                    inter.stride(0), self.w2_col.stride(0), self.w2_col.stride(1), self.s2_col.stride(0), self.s2_col.stride(1), pair_out.stride(0),
                    K=self.inter, N=self.latent,
                    BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128,
                    num_warps=4, num_stages=stages,
                )
        else:
            inter_e = torch.empty((total_pairs, self.inter // 2), dtype=x.dtype, device=device)
            inter_o = torch.empty((total_pairs, self.inter // 2), dtype=x.dtype, device=device)
            _mxfp4_grouped_up_kernel[(total_tiles, triton.cdiv(self.inter, block_n))](
                x_even, x_odd, tok_idx,
                tile_expert, tile_start, tile_len,
                self.w1, self.s1, inter_e, inter_o,
                x_even.stride(0), self.w1.stride(0), self.w1.stride(1), self.s1.stride(0), self.s1.stride(1), inter_e.stride(0),
                K_HALF=self.latent // 2, N=self.inter,
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_KH=64,
                CLAMP_SCALE=self.clamp_scale,
                num_warps=4, num_stages=stages,
            )

            pair_out = torch.zeros((pairs_total, self.latent), dtype=torch.float32, device=device)
            _mxfp4_grouped_down_kernel[(total_tiles, triton.cdiv(self.latent, block_n))](
                inter_e, inter_o, pair_idx, flat_w,
                tile_expert, tile_start, tile_len,
                self.w2, self.s2, pair_out,
                inter_e.stride(0), self.w2.stride(0), self.w2.stride(1), self.s2.stride(0), self.s2.stride(1), pair_out.stride(0),
                K_HALF=self.inter // 2, N=self.latent,
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_KH=64,
                num_warps=4, num_stages=stages,
            )
        return pair_out.view(m, topk, self.latent).sum(dim=1).to(x.dtype)


def load_mxfp4_experts(w, prefix: str, num_experts: int, inter: int, latent: int, device: torch.device,
                       clamp_scale: float = 16.0) -> MxFp4Experts:
    w1 = torch.empty((num_experts, inter, latent // 2), dtype=torch.uint8, device=device)
    s1 = torch.empty((num_experts, inter, latent // 32), dtype=torch.uint8, device=device)
    w2 = torch.empty((num_experts, latent, inter // 2), dtype=torch.uint8, device=device)
    s2 = torch.empty((num_experts, latent, inter // 32), dtype=torch.uint8, device=device)
    for e in range(num_experts):
        ep = f"{prefix}.experts.{e}"
        w1[e].copy_(w.get(f"{ep}.w1.weight"), non_blocking=True)
        s1[e].copy_(w.get(f"{ep}.w1.weight_scale"), non_blocking=True)
        w2[e].copy_(w.get(f"{ep}.w2.weight"), non_blocking=True)
        s2[e].copy_(w.get(f"{ep}.w2.weight_scale"), non_blocking=True)
    return MxFp4Experts(w1, s1, w2, s2, clamp_scale=clamp_scale)


class NemochonkMoe:
    """Latent shortcut MoE block: pre-attention shortcut routed MXFP4 experts + post-attention MXFP8 shared expert."""

    def __init__(self, w, prefix: str, device: torch.device, target, *, has_wide_reader: bool = True,
                 use_nf12: bool = False):
        self.num_experts = target.num_experts
        self.topk = target.experts_per_token
        self.routed_scale = target.routed_scaling_factor
        self.eps = target.rms_norm_eps
        self.router_tc = os.environ.get("HIBANA_NEMOCHONK_ROUTER_TC", "0") == "1"

        self.gate_weight = w.get(f"{prefix}.gate.weight").to(device=device, dtype=torch.bfloat16).contiguous()
        self.router_biases = w.get(f"{prefix}.router_biases").to(device=device, dtype=torch.float32).contiguous()
        _lat7 = os.environ.get("HIBANA_NEMOCHONK_LATENT_DOWN_ASYM7", "0") == "1"  # Trial 258
        self.down_proj = Bf16Linear.load(w, [f"{prefix}.routed_expert_down_proj.weight"], device, use_nf12=use_nf12,
                                         use_q8asym=_lat7 or os.environ.get("HIBANA_NEMOCHONK_LATENT_DOWN_ASYM6", "0") == "1",
                                         q8asym_bits=7 if _lat7 else 0)
        self.routed_norm = RMSNorm(w.get(f"{prefix}.routed_expert_norm.weight").to(device), self.eps)
        _q4_up = fourbit_enabled(prefix, "latup")
        self.up_proj = Bf16Linear.load(w, [f"{prefix}.routed_expert_up_proj.weight"], device, use_nf12=use_nf12,
                                       use_q8asym=os.environ.get("HIBANA_NEMOCHONK_Q8G32_ASYM", "0") == "1" or _q4_up, q8asym_4bit=_q4_up)
        self.shared = ClampedReLU2MLP(w, f"{prefix}.shared_experts", device, clamp_scale=16.0)
        self.shortcut_norm = w.get(f"{prefix}.shortcut_moe_pre_norm.weight").to(device).contiguous()
        self.shortcut_read_logit = (
            w.get(f"{prefix}.shortcut_moe_reader.read_logit").to(device=device, dtype=torch.float32).contiguous()
            if has_wide_reader else None
        )
        self._nf11_route_max_rows = 12 if current().nemochonk_nf11_multi else 4
        self._nf11_route_down = None
        if (os.environ.get("HIBANA_NEMOCHONK_FUSE_ROUTE_DOWN", "1") == "1"
                and getattr(self.down_proj, "nf11", None) is not None
                and self.num_experts == 512
                and self.gate_weight.shape[0] == 512
                and self.down_proj.weight.shape[0] == 768):
            from hibana.kernels import nf11 as _nf11
            self._nf11_route_down = _nf11.pack(torch.cat([self.gate_weight, self.down_proj.weight], dim=0).contiguous())
            self.down_proj.nf11 = None
        self.experts = load_mxfp4_experts(
            w, prefix, target.num_experts, target.moe_intermediate_size, target.moe_latent_size, device, clamp_scale=16.0,
        )

    @property
    def bytes(self) -> int:
        _frd = self._nf11_route_down.bytes if self._nf11_route_down is not None else 0
        return (self.gate_weight.numel() * 2 + self.router_biases.numel() * 4 + self.down_proj.bytes + _frd
                + self.up_proj.bytes + self.shared.bytes + self.experts.bytes)

    def linears(self, prefix: str):
        yield f"{prefix}.routed_expert_down_proj", self.down_proj
        yield f"{prefix}.routed_expert_up_proj", self.up_proj
        yield from self.shared.linears(f"{prefix}.shared_experts")

    def forward(self, ffn_in: torch.Tensor, shortcut_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (routed_out, shared_out), both BF16 [T, H]."""
        shared_out = self.shared(ffn_in)
        return self.routed(shortcut_in), shared_out

    def routed(self, shortcut_in: torch.Tensor) -> torch.Tensor:
        """The routed experts alone: they read the pre-attention shortcut, so they do not depend on the mixer."""
        if (self._nf11_route_down is not None and shortcut_in.is_cuda and shortcut_in.dtype == torch.bfloat16
                and 0 < shortcut_in.shape[0] <= self._nf11_route_max_rows and self.topk <= 16):
            from hibana.kernels import mxfp4_moe, nf11 as _nf11
            biased, raw_sig, latent = _nf11.route_down(shortcut_in, self._nf11_route_down, self.router_biases, 512)
            topk_weights, topk_ids = mxfp4_moe.topk_512(biased, raw_sig, self.topk, self.routed_scale)
            routed_latent = self.experts(latent, topk_ids, topk_weights)
            return self.up_proj(self.routed_norm(routed_latent))
        if (shortcut_in.is_cuda and shortcut_in.dtype == torch.bfloat16
                and 0 < shortcut_in.shape[0] <= 8 and self.num_experts == 512 and self.topk <= 16):
            from hibana.kernels import mxfp4_moe
            topk_weights, topk_ids = mxfp4_moe.route_512(
                shortcut_in, self.gate_weight, self.router_biases, self.topk, self.routed_scale,
            )
        elif shortcut_in.is_cuda and shortcut_in.dtype == torch.bfloat16 and 8 < shortcut_in.shape[0] <= 32:
            sc = shortcut_in.contiguous()
            n_exp, k_dim = self.gate_weight.shape
            router_logits = torch.empty((sc.shape[0], n_exp), dtype=torch.float32, device=shortcut_in.device)
            _bf16_router_fp32_kernel[(sc.shape[0], triton.cdiv(n_exp, 32))](
                sc, self.gate_weight, router_logits, sc.stride(0), self.gate_weight.stride(0), router_logits.stride(0),
                N=n_exp, K=k_dim, BLOCK_N=32, BLOCK_K=256, num_warps=4,
            )
            topk_weights, topk_ids = sigmoid_bias_topk(router_logits, self.router_biases, self.topk, self.routed_scale)
        elif (self.router_tc and shortcut_in.is_cuda and shortcut_in.dtype == torch.bfloat16
                and self.gate_weight.shape[0] % 64 == 0 and self.gate_weight.shape[1] % 64 == 0 and shortcut_in.shape[0] > TENSOR_CORE_MIN_ROWS):
            topk_weights, topk_ids = sigmoid_bias_topk(
                router_logits_tc(shortcut_in, self.gate_weight), self.router_biases, self.topk, self.routed_scale)
        else:
            router_logits = F.linear(shortcut_in.float(), self.gate_weight.float())
            topk_weights, topk_ids = sigmoid_bias_topk(router_logits, self.router_biases, self.topk, self.routed_scale)
        latent = self.down_proj(shortcut_in)
        routed_latent = self.experts(latent, topk_ids, topk_weights)
        return self.up_proj(self.routed_norm(routed_latent))
