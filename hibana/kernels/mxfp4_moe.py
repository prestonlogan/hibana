"""Native MXFP4 routed experts (K9) and fused sigmoid score-space routing (K10) for NemoChonk.

Routed experts (`E=512, K=768, I=4096, topk=10`, non-gated `w1` + `clamped_relu2(16.0)` + `w2`):
- Small `M` (`M <= 64` for decode/verify): native CUDA kernel (`csrc/mxfp4_moe.cu`)
  reading linear checkpoint `[E, N, K//2]` + `[E, N, K//32]` E8M0 tensors directly and dequantizing in registers.
- Large `M` (prefill): SM 12.1 CuTe DSL / FlashInfer grouped FP4 GEMM with fused `clamped_relu2(16.0)` + inline
  MXFP8 quantization and deterministic weighted combine.

Routing (K10):
- `sigmoid_score_route`: fused `sigmoid(logits) + router_biases` (`score` bias space, lower-id tie-break,
  `routed_scale=3.16`, optional `slots` mask).
- `sigmoid_score_route_budget`: `route_budget` sharing variant preserving top-`keep` per token under expert cap.
"""
from __future__ import annotations

import functools
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "mxfp4_moe.cu"
_ROUTE_CANDIDATES = 20
BUDGET_MAX_ROWS = 128  # `kBudgetMaxR` in csrc/mxfp4_moe.cu


@functools.cache
def _module():
    return load_cuda_extension("hibana_mxfp4_moe", _SRC)


# ------------------------------------------------------------------ K10: Sigmoid score-space routing + route_budget


def sigmoid_score_route(
    logits: torch.Tensor,
    router_biases: torch.Tensor | None = None,
    *,
    topk: int = 10,
    routed_scale: float = 3.16,
    slots: torch.Tensor | None = None,
    steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid + score-space bias top-k routing (lower-id tie-break, renormalized * `routed_scale`).

    Returns `(ids int32 [M, topk], weights float32 [M, topk])`. Padded rows (`slots[r // steps] == 0`)
    receive `ids = E` and `weights = 0.0`.
    """
    m, e = logits.shape
    assert logits.stride(-1) == 1
    ids = torch.empty((m, topk), dtype=torch.int32, device=logits.device)
    weights = torch.empty((m, topk), dtype=torch.float32, device=logits.device)
    if m == 0:
        return ids, weights
    # Note: tl.arange requires power of 2 -> pad TOPK_PAD = next_power_of_2(topk)
    _sigmoid_score_route_pow2(logits, router_biases, ids, weights, topk, routed_scale, slots, steps)
    return ids, weights


@triton.jit
def _sigmoid_score_route_p2_kernel(
    Logits, Bias, Slots, Ids, Weights,
    stride_l, E: tl.constexpr, TOPK: tl.constexpr, KP: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_E: tl.constexpr, STEPS: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_SLOTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_E)
    mask = cols < E
    logits = tl.load(Logits + row * stride_l + cols, mask=mask, other=0.0).to(tl.float32)
    scores = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if HAS_BIAS:
        bias = tl.load(Bias + cols, mask=mask, other=0.0).to(tl.float32)
        keys = scores + bias
    else:
        keys = scores
    keys = tl.where(mask, keys, float("-inf"))
    keys = tl.where(keys != keys, float("inf"), keys)

    real = True
    if HAS_SLOTS:
        real = tl.load(Slots + row // STEPS) != 0

    work = keys
    chosen_scores = tl.zeros((KP,), dtype=tl.float32)
    chosen_ids = tl.zeros((KP,), dtype=tl.int32)
    k_idx = tl.arange(0, KP)
    total = 0.0
    for k in tl.static_range(TOPK):
        best = tl.max(work, 0)
        pick = tl.min(tl.where(work == best, cols, BLOCK_E), 0)
        hit = cols == pick
        sc = tl.sum(tl.where(hit, scores, 0.0), 0)
        total += sc
        chosen_ids = tl.where(k_idx == k, pick.to(tl.int32), chosen_ids)
        chosen_scores = tl.where(k_idx == k, sc, chosen_scores)
        work = tl.where(hit, float("-inf"), work)

    safe_total = tl.where(total > 0.0, total, 1.0)
    w = tl.where(total > 0.0, tl.div_rn(chosen_scores, safe_total) * SCALE, 0.0)
    chosen_ids = tl.where(real, chosen_ids, E)
    w = tl.where(real, w, 0.0)
    k_mask = k_idx < TOPK
    tl.store(Ids + row * TOPK + k_idx, chosen_ids, mask=k_mask)
    tl.store(Weights + row * TOPK + k_idx, w, mask=k_mask)


def _sigmoid_score_route_pow2(logits, bias, ids, weights, topk, routed_scale, slots, steps):
    m, e = logits.shape
    kp = max(2, triton.next_power_of_2(topk))
    block_e = triton.next_power_of_2(e)
    _sigmoid_score_route_p2_kernel[(m,)](
        logits,
        bias if bias is not None else logits,
        slots if slots is not None else ids,
        ids,
        weights,
        logits.stride(0),
        E=e,
        TOPK=topk,
        KP=kp,
        SCALE=float(routed_scale),
        BLOCK_E=block_e,
        STEPS=steps,
        HAS_BIAS=bias is not None,
        HAS_SLOTS=slots is not None,
        num_warps=4,
    )


def sigmoid_score_route_budget(
    logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    k: int,
    keep: int,
    budget: int,
    *,
    routed_scale: float = 3.16,
    slots: torch.Tensor | None = None,
    steps: int = 1,
    per_request: int = 0,
    min_cap: int = 0,
    strict: bool = False,
    min_keep: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Budgeted expert sharing for sigmoid + score-space bias routing (`routed_scale=3.16`), for CUDA logits of at
    most `BUDGET_MAX_ROWS` rows and 1024 experts. Each live row keeps its top `keep`; with `slots` and `min_keep`,
    `keep` is the most and the kernel guarantees `max(min(min_keep, keep), min(keep, 2 * cap // live rows))` from the
    live requests on the device."""
    r, e = logits.shape
    dev = logits.device
    ids = torch.empty((r, k), dtype=torch.int32, device=dev)
    w = torch.empty((r, k), dtype=torch.float32, device=dev)
    if r == 0:
        return ids, w

    if not (
        logits.is_cuda
        and logits.stride(-1) == 1
        and logits.dtype in (torch.float32, torch.bfloat16)
        and r <= BUDGET_MAX_ROWS
        and e <= 1024
        and k <= min(_ROUTE_CANDIDATES, e)
        and keep >= 0
        and (min_keep is None or min_keep >= 0)
        and (
            router_biases is None
            or (
                router_biases.is_cuda
                and router_biases.is_contiguous()
                and router_biases.dtype in (torch.float32, torch.bfloat16)
            )
        )
        and (slots is None or (slots.is_cuda and slots.is_contiguous() and slots.dtype == torch.int32))
    ):
        raise ValueError(
            f"sigmoid_score_route_budget needs CUDA float32 or bfloat16 logits of at most {BUDGET_MAX_ROWS} rows and "
            f"1024 experts; got {tuple(logits.shape)} {logits.dtype} on {dev}"
        )
    _module().sigmoid_score_route_budget_cuda(
        logits, router_biases, slots, ids, w,
        k, keep, budget, float(routed_scale), steps, per_request, min_cap, strict, -1 if min_keep is None else min_keep,
    )
    return ids, w


# ------------------------------------------------------------------ K9: routed MXFP4 experts


def swizzle_scales_inplace(s: torch.Tensor) -> torch.Tensor:
    """Swizzle `[E, N, G]` uint8 E8M0 block scales to SM120 128x4 layout in-place (<= 2 MB transient)."""
    if s.numel() == 0:
        return s
    if s.is_contiguous():
        _module().swizzle_sfb_128x4_inplace_cuda(s)
        return s
    swz = _module().swizzle_sfb_128x4_cuda(s.contiguous())
    s.copy_(swz)
    return s


def mxfp4_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    max_experts: int | None = None,
    scales_swizzled: bool = False,
    allow_sm121: bool = True,
    allow_w4a8: bool = True,
) -> torch.Tensor:
    """Non-gated MXFP4 routed experts (`w1 -> clamped_relu2(16.0) -> w2`) with deterministic weighted combine.

    - `x`: `[M, K]` BF16
    - `ids`: `[M, topk]` int32 (`< 0` or `>= E` skipped)
    - `weights`: `[M, topk]` FP32
    - `w1`: `[E, I, K // 2]` uint8, `s1`: `[E, I, K // 32]` uint8 E8M0
    - `w2`: `[E, K, I // 2]` uint8, `s2`: `[E, K, I // 32]` uint8 E8M0
    - `allow_w4a8`: False keeps BF16 activations for every call of at most 64 rows (E4M3 activations above 8 rows
      otherwise), so a row's result does not depend on how many rows share the call
    Returns `[M, K]` BF16.
    """
    m, k = x.shape
    e, inter, _ = w1.shape
    topk = ids.shape[1]
    if m == 0:
        return torch.empty((0, k), dtype=x.dtype, device=x.device)

    ids_i32 = ids.to(torch.int32).contiguous() if ids.dtype != torch.int32 or not ids.is_contiguous() else ids
    wts_f32 = weights.float().contiguous() if weights.dtype != torch.float32 or not weights.is_contiguous() else weights

    # Small-M native CUDA path (decode/verify): SM121 W4A8 Tensor Core MMA (or scalar fallback).
    if m <= 64 and m * topk <= 1024 and e <= 1024:
        mx = max_experts if max_experts is not None else min(e, m * topk)
        return _module().mxfp4_moe_small(
            x.contiguous(), ids_i32, wts_f32, w1, s1, w2, s2, float(clamp_scale), mx, scales_swizzled, allow_w4a8
        )

    # Large-M prefill via FlashInfer's SM120/SM121 grouped MXFP8xMXFP4 Tensor Core GEMM
    if not (x.is_cuda and x.dtype == torch.bfloat16 and e > 1 and k % 128 == 0 and inter % 128 == 0):
        raise ValueError("mxfp4_moe prefill needs CUDA BF16 input, more than one expert and K, I multiples of 128")
    from flashinfer.gemm import group_gemm_mxfp4_nt_groupwise

    mod = _module()
    m_indptr, sf_offsets, tok_idx, row_exp, row_loc, where, p_pad, sf_rows = mod.mxfp4_plan_padded4(ids_i32, e)
    if p_pad == 0:
        return torch.zeros((m, k), dtype=x.dtype, device=x.device)
    tn_up = 64 if m < 512 else 128
    tn_dn = 32 if m <= 2048 else 64
    aq, a_sf = mod.grouped_quant_mxfp8_cuda(
        x.contiguous(), tok_idx, row_exp, row_loc, sf_offsets, sf_rows, False, float(clamp_scale), m_indptr,
    )
    s1_sw = s1.contiguous() if scales_swizzled else mod.swizzle_sfb_128x4_cuda(s1.contiguous())
    use_fused_up = False
    if allow_sm121:
        from hibana.kernels.cute.mxfp4_moe_sm121 import (
            grouped_mxfp4_up_fused_quant_sm121,
            is_compiled as _cute_up_is_compiled,
            is_supported as _cute_up_is_supported,
            select_tile_config as _cute_up_tile_cfg,
        )
        if _cute_up_is_supported(x.device, e, inter, k):
            tm_cu, tn_cu, ab_cu = _cute_up_tile_cfg(m)
            if not torch.cuda.is_current_stream_capturing() or _cute_up_is_compiled(
                x.device, e, inter, k, tm_cu, tn_cu, ab_cu
            ):
                hq, h_sf = grouped_mxfp4_up_fused_quant_sm121(
                    aq, w1, a_sf, s1_sw, m_indptr, sf_offsets, float(clamp_scale),
                    tile_m=tm_cu, tile_n=tn_cu, ab_stage=ab_cu,
                )
                use_fused_up = True
    if not use_fused_up:
        h = group_gemm_mxfp4_nt_groupwise(
            aq, w1, a_sf, s1_sw, m_indptr,
            tile_m=128, tile_n=tn_up, tile_k=128, swap_ab=True, out_dtype=torch.bfloat16,
        )
        hq, h_sf = mod.grouped_quant_mxfp8_cuda(
            h, tok_idx, row_exp, row_loc, sf_offsets, sf_rows, True, float(clamp_scale), m_indptr,
        )
    s2_sw = s2.contiguous() if scales_swizzled else mod.swizzle_sfb_128x4_cuda(s2.contiguous())
    y_sorted = group_gemm_mxfp4_nt_groupwise(
        hq, w2, h_sf, s2_sw, m_indptr,
        tile_m=128, tile_n=tn_dn, tile_k=128, swap_ab=True, out_dtype=torch.bfloat16,
    )
    return mod.mxfp4_combine_sorted_cuda(y_sorted, where.view(m, topk), wts_f32, k)
