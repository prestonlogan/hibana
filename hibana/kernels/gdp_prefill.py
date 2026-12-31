# Adapted from sharar-project/hibana feat/nemochonk (commit 841da1424, Apache-2.0, Chi-Chih Chang).
# Native chunked U=3 Householder GDP prefill kernel (K4) with stable_numerics FP32 hi+lo recurrence.
"""Native chunked U=3 Householder Gated Delta Product (GDP) prefill kernel (K4).

Computes exact U=3 GDP over packed varlen sequences (`cu_seqlens`) without 3x token expansion into `fla`:
- Chunk size `BT = 16` tokens -> `3 * 16 = 48` Householder updates partitioned into 3 exact `[16, ...]` blocks.
- Default fast path (`mode="ho"`, `stable_numerics=False`): GQA-shared Stage 1 (`_gdp_intra_gqa_kernel`)
  computes `q_norm`, `k_norm`, and `K @ K^T` once per GQA Q/K head (`H=8` vs `HV=24`), solves `(I+A)^{-1}`
  via exact 4-step Neumann doubling, and writes `W, U`; fused Stage 2+3 (`_gdp_fwd_ho_gqa_kernel`)
  streams recurrence + output in registers without `v_new_buf` or `h_chunks_buf`.
- Exact precision path (`stable_numerics=True`): `_gdp_intra_hilo_kernel` + `_gdp_fwd_ho_hilo_kernel` keep FP32
  state & intermediates using RN-rounded hi+lo BF16 Tensor Core dots.
- 3-kernel Triton fallback (`HIBANA_GDN_PREFILL=triton`): `_gdp_intra_kernel` + `_gdp_fwd_h_kernel` + `_gdp_fwd_o_kernel`.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from hibana.engine.config import current
from hibana.kernels.fla.index import prepare_chunk_indices, prepare_chunk_offsets
from hibana.kernels.gdp_state import _store_gdp_state

BT: tl.constexpr = tl.constexpr(16)  # tokens per chunk; 3 * 16 = 48 Householder steps (3 blocks of 16)
BC: tl.constexpr = tl.constexpr(16)

_GDP_WORKSPACE_POOL: dict[torch.device, torch.Tensor] = {}
_GDP_DUMMY_POOL: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _alloc_gdp_workspaces(
    device: torch.device,
    specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    capturing: bool,
) -> list[torch.Tensor]:
    if capturing:
        return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs]
    total_bytes = 0
    offsets: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
    for shape, dtype in specs:
        elems = 1
        for d in shape:
            elems *= d
        eb = 2 if dtype == torch.bfloat16 else 4
        aligned = (total_bytes + 255) & ~255
        offsets.append((aligned, elems * eb, shape, dtype))
        total_bytes = aligned + elems * eb
    pool = _GDP_WORKSPACE_POOL.get(device)
    if pool is None or pool.numel() < total_bytes:
        pool = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        _GDP_WORKSPACE_POOL[device] = pool
    return [pool[off : off + nbytes].view(dtype).view(shape) for off, nbytes, shape, dtype in offsets]


def _gdp_dummies(device: torch.device, n_seqs: int, capturing: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if capturing:
        return (
            torch.empty((1, 1), dtype=torch.float32, device=device),
            torch.zeros((n_seqs,), dtype=torch.int32, device=device),
            torch.empty((2,), dtype=torch.bfloat16, device=device),
        )
    entry = _GDP_DUMMY_POOL.get(device)
    if entry is None or entry[1].numel() < n_seqs:
        entry = (
            torch.empty((1, 1), dtype=torch.float32, device=device),
            torch.zeros((max(n_seqs, 256),), dtype=torch.int32, device=device),
            torch.empty((2,), dtype=torch.bfloat16, device=device),
        )
        _GDP_DUMMY_POOL[device] = entry
    return entry[0], entry[1][:n_seqs], entry[2]


@triton.jit
def _dot_fp32_hilo(a, b):
    """Emulate FP32 matmul via RN-rounded hi+lo BF16 Tensor Core dots (zero TF32 truncation bias)."""
    a_hi = a.to(tl.bfloat16)
    a_lo = (a - a_hi.to(tl.float32)).to(tl.bfloat16)
    b_hi = b.to(tl.bfloat16)
    b_lo = (b - b_hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(a_hi, b_hi)
    acc += tl.dot(a_hi, b_lo)
    acc += tl.dot(a_lo, b_hi)
    return acc


@triton.jit
def _solve_tril_16(A):
    """Invert (I + A) where A is strictly lower-triangular [16, 16] via forward substitution."""
    o = tl.arange(0, 16)
    T = -A
    for i in range(2, 16):
        row = tl.sum(tl.where((o == i)[:, None], T, 0.0), 0)
        row = tl.where(o < i, row, 0.0)
        row = row + tl.sum(row[:, None] * T, 0)
        T = tl.where((o == i)[:, None], row[None, :], T)
    T = tl.where(o[:, None] > o[None, :], T, tl.where(o[:, None] == o[None, :], 1.0, 0.0))
    return T


@triton.jit
def _solve_tril_16_neumann(A):
    """Invert (I + A) for strictly lower-triangular 16x16 A via (I-A)(I+A^2)(I+A^4)(I+A^8) since A^16 == 0."""
    o = tl.arange(0, 16)
    eye = tl.where(o[:, None] == o[None, :], 1.0, 0.0)
    A2 = tl.dot(A, A, input_precision="tf32")
    A4 = tl.dot(A2, A2, input_precision="tf32")
    A8 = tl.dot(A4, A4, input_precision="tf32")
    P1 = tl.dot(eye - A, eye + A2, input_precision="tf32")
    P2 = tl.dot(P1, eye + A4, input_precision="tf32")
    T = tl.dot(P2, eye + A8, input_precision="tf32")
    return tl.where(o[:, None] > o[None, :], T, eye)


@triton.jit
def _load_k_block(
    k_ptr,
    tok_start,
    head,
    L,
    stride_kt,
    stride_kh,
    stride_ku,
    m_off: tl.constexpr,
    K: tl.constexpr,
):
    """Load 16 Householder k vectors starting at step `m_off` (m = 3*t + u), L2-normalize in FP32."""
    m = m_off + tl.arange(0, 16)
    t = m // 3
    u = m % 3
    valid = t < L
    cols = tl.arange(0, K)
    ptrs = k_ptr + (tok_start + t[:, None]).to(tl.int64) * stride_kt + head * stride_kh + u[:, None] * stride_ku + cols[None, :]
    kf = tl.load(ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(kf * kf, 1) + 1e-6)
    return tl.where(valid[:, None], kf * inv[:, None], 0.0)


@triton.jit
def _load_v_block(
    v_ptr,
    tok_start,
    hv,
    L,
    stride_vt,
    stride_vh,
    stride_vu,
    m_off: tl.constexpr,
    V: tl.constexpr,
):
    m = m_off + tl.arange(0, 16)
    t = m // 3
    u = m % 3
    valid = t < L
    cols = tl.arange(0, V)
    ptrs = v_ptr + (tok_start + t[:, None]).to(tl.int64) * stride_vt + hv * stride_vh + u[:, None] * stride_vu + cols[None, :]
    return tl.load(ptrs, mask=valid[:, None], other=0.0).to(tl.float32)


@triton.jit
def _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, m_off: tl.constexpr):
    m = m_off + tl.arange(0, 16)
    t = m // 3
    u = m % 3
    valid = t < L
    ptrs = beta_ptr + (tok_start + t).to(tl.int64) * stride_bt + hv * stride_bh + u * stride_bu
    return tl.load(ptrs, mask=valid, other=0.0).to(tl.float32)


@triton.jit
def _gather_g16(G_tok, m_off: tl.constexpr):
    """Map token cumulative decays G_tok[0..15] to 16 Householder steps m_off..m_off+15 (t = m // 3)."""
    t_step = (m_off + tl.arange(0, 16)) // 3
    t_idx = tl.arange(0, 16)
    return tl.sum(tl.where(t_step[:, None] == t_idx[None, :], G_tok[None, :], 0.0), 1)


@triton.jit(do_not_specialize=["T"])
def _gdp_intra_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    cu_seqlens,
    chunk_indices,
    q_norm_buf,
    k_norm_buf,
    g_cum_buf,
    w_buf,
    u_buf,
    stride_qt, stride_qh,
    stride_kt, stride_kh, stride_ku,
    stride_vt, stride_vh, stride_vu,
    stride_gt, stride_gh,
    stride_bt, stride_bh, stride_bu,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_nh = tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
        hv = i_nh % HV
    else:
        n_chunks = tl.cdiv(T, BT)
        i_n = i_nh // HV
        hv = i_nh % HV
        i_t = i_c
        bos = i_n.to(tl.int64) * T
        seq_len = T
    head = hv // (HV // H)
    tok_start = bos + i_t * BT
    L = tl.minimum(BT, seq_len - i_t * BT)
    if L <= 0:
        return

    # 1. Token cumulative log-decay G_tok [16] and normalized q [16, K]
    t_idx = tl.arange(0, 16)
    t_valid = t_idx < L
    g_tok = tl.load(g_ptr + (tok_start + t_idx).to(tl.int64) * stride_gt + hv * stride_gh, mask=t_valid, other=0.0).to(tl.float32)
    G_tok = tl.cumsum(g_tok, 0)
    G_tok = tl.where(t_valid, G_tok, 0.0)
    tl.store(g_cum_buf + (i_c * HV + hv) * 16 + t_idx, G_tok)

    cols_k = tl.arange(0, K)
    qf = tl.load(q_ptr + (tok_start + t_idx[:, None]).to(tl.int64) * stride_qt + head * stride_qh + cols_k[None, :], mask=t_valid[:, None], other=0.0).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6) * SCALE
    qn = tl.where(t_valid[:, None], qf * q_inv[:, None], 0.0).to(tl.bfloat16)
    tl.store(q_norm_buf + (i_c * HV + hv) * (16 * K) + t_idx[:, None] * K + cols_k[None, :], qn)

    # 2. Load and normalize the 3 x 16 = 48 Householder keys & values
    k0 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 0, K)
    k1 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 16, K)
    k2 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 32, K)

    k_base = k_norm_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
    tl.store(k_base + (0 + t_idx[:, None]) * K + cols_k[None, :], k0.to(tl.bfloat16))
    tl.store(k_base + (16 + t_idx[:, None]) * K + cols_k[None, :], k1.to(tl.bfloat16))
    tl.store(k_base + (32 + t_idx[:, None]) * K + cols_k[None, :], k2.to(tl.bfloat16))

    b0 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 0)
    b1 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 16)
    b2 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 32)

    G0 = _gather_g16(G_tok, 0)
    G1 = _gather_g16(G_tok, 16)
    G2 = _gather_g16(G_tok, 32)

    # 3. Build strictly lower-triangular blocks of A[m, m'] = beta_m * exp(G_m - G_{m'}) * (k_m . k_{m'})
    o = tl.arange(0, 16)
    strict_lt = o[:, None] > o[None, :]

    m0 = (0 + o) < L * 3
    m1 = (16 + o) < L * 3
    m2 = (32 + o) < L * 3

    A00 = tl.dot(k0, tl.trans(k0), input_precision="tf32")
    A00 = tl.where(strict_lt & m0[:, None] & m0[None, :], A00 * b0[:, None] * tl.exp(tl.minimum(G0[:, None] - G0[None, :], 0.0)), 0.0)

    A11 = tl.dot(k1, tl.trans(k1), input_precision="tf32")
    A11 = tl.where(strict_lt & m1[:, None] & m1[None, :], A11 * b1[:, None] * tl.exp(tl.minimum(G1[:, None] - G1[None, :], 0.0)), 0.0)

    A22 = tl.dot(k2, tl.trans(k2), input_precision="tf32")
    A22 = tl.where(strict_lt & m2[:, None] & m2[None, :], A22 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G2[None, :], 0.0)), 0.0)

    A10 = tl.dot(k1, tl.trans(k0), input_precision="tf32")
    A10 = tl.where(m1[:, None] & m0[None, :], A10 * b1[:, None] * tl.exp(tl.minimum(G1[:, None] - G0[None, :], 0.0)), 0.0)

    A20 = tl.dot(k2, tl.trans(k0), input_precision="tf32")
    A20 = tl.where(m2[:, None] & m0[None, :], A20 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G0[None, :], 0.0)), 0.0)

    A21 = tl.dot(k2, tl.trans(k1), input_precision="tf32")
    A21 = tl.where(m2[:, None] & m1[None, :], A21 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G1[None, :], 0.0)), 0.0)

    # 4. Solve (I + A)^{-1} across the 3 blocks
    T00 = _solve_tril_16(A00)
    T11 = _solve_tril_16(A11)
    T22 = _solve_tril_16(A22)

    T10 = -tl.dot(T11, tl.dot(A10, T00, input_precision="tf32"), input_precision="tf32")
    T21 = -tl.dot(T22, tl.dot(A21, T11, input_precision="tf32"), input_precision="tf32")
    T20 = -tl.dot(T22, tl.dot(A20, T00, input_precision="tf32") + tl.dot(A21, T10, input_precision="tf32"), input_precision="tf32")

    # 5. Compute W = T_inv @ (k * (beta * exp(G))) and U = T_inv @ (v * beta)
    kw0 = k0 * (b0 * tl.exp(G0))[:, None]
    kw1 = k1 * (b1 * tl.exp(G1))[:, None]
    kw2 = k2 * (b2 * tl.exp(G2))[:, None]

    W0 = tl.dot(T00, kw0, input_precision="tf32")
    W1 = tl.dot(T10, kw0, input_precision="tf32") + tl.dot(T11, kw1, input_precision="tf32")
    W2 = tl.dot(T20, kw0, input_precision="tf32") + tl.dot(T21, kw1, input_precision="tf32") + tl.dot(T22, kw2, input_precision="tf32")

    w_base = w_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
    tl.store(w_base + (0 + t_idx[:, None]) * K + cols_k[None, :], W0.to(tl.bfloat16))
    tl.store(w_base + (16 + t_idx[:, None]) * K + cols_k[None, :], W1.to(tl.bfloat16))
    tl.store(w_base + (32 + t_idx[:, None]) * K + cols_k[None, :], W2.to(tl.bfloat16))

    v0 = _load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 0, V) * b0[:, None]
    v1 = _load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 16, V) * b1[:, None]
    v2 = _load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 32, V) * b2[:, None]

    U0 = tl.dot(T00, v0, input_precision="tf32")
    U1 = tl.dot(T10, v0, input_precision="tf32") + tl.dot(T11, v1, input_precision="tf32")
    U2 = tl.dot(T20, v0, input_precision="tf32") + tl.dot(T21, v1, input_precision="tf32") + tl.dot(T22, v2, input_precision="tf32")

    cols_v = tl.arange(0, V)
    u_base = u_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)
    tl.store(u_base + (0 + t_idx[:, None]) * V + cols_v[None, :], U0.to(tl.bfloat16))
    tl.store(u_base + (16 + t_idx[:, None]) * V + cols_v[None, :], U1.to(tl.bfloat16))
    tl.store(u_base + (32 + t_idx[:, None]) * V + cols_v[None, :], U2.to(tl.bfloat16))


@triton.jit(do_not_specialize=["T"])
def _gdp_intra_hilo_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    cu_seqlens,
    chunk_indices,
    q_norm_buf,
    k_norm_buf,
    g_cum_buf,
    w_buf,
    u_buf,
    stride_qt, stride_qh,
    stride_kt, stride_kh, stride_ku,
    stride_vt, stride_vh, stride_vu,
    stride_gt, stride_gh,
    stride_bt, stride_bh, stride_bu,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """High-precision Stage 1 keeping FP32 buffers via RN hi+lo BF16 Tensor Core dots."""
    i_c = tl.program_id(0)
    i_nh = tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
        hv = i_nh % HV
    else:
        i_n = i_nh // HV
        hv = i_nh % HV
        i_t = i_c
        bos = i_n.to(tl.int64) * T
        seq_len = T
    head = hv // (HV // H)
    tok_start = bos + i_t * BT
    L = tl.minimum(BT, seq_len - i_t * BT)
    if L <= 0:
        return

    t_idx = tl.arange(0, 16)
    t_valid = t_idx < L
    g_tok = tl.load(g_ptr + (tok_start + t_idx).to(tl.int64) * stride_gt + hv * stride_gh, mask=t_valid, other=0.0).to(tl.float32)
    G_tok = tl.where(t_valid, tl.cumsum(g_tok, 0), 0.0)
    tl.store(g_cum_buf + (i_c * HV + hv) * 16 + t_idx, G_tok)

    cols_k = tl.arange(0, K)
    qf = tl.load(q_ptr + (tok_start + t_idx[:, None]).to(tl.int64) * stride_qt + head * stride_qh + cols_k[None, :], mask=t_valid[:, None], other=0.0).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6) * SCALE
    qn = tl.where(t_valid[:, None], qf * q_inv[:, None], 0.0)
    tl.store(q_norm_buf + (i_c * HV + hv) * (16 * K) + t_idx[:, None] * K + cols_k[None, :], qn)

    k0 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 0, K)
    k1 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 16, K)
    k2 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 32, K)
    k_base = k_norm_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
    tl.store(k_base + (0 + t_idx[:, None]) * K + cols_k[None, :], k0)
    tl.store(k_base + (16 + t_idx[:, None]) * K + cols_k[None, :], k1)
    tl.store(k_base + (32 + t_idx[:, None]) * K + cols_k[None, :], k2)

    b0 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 0)
    b1 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 16)
    b2 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 32)
    G0 = _gather_g16(G_tok, 0)
    G1 = _gather_g16(G_tok, 16)
    G2 = _gather_g16(G_tok, 32)

    o = tl.arange(0, 16)
    strict_lt = o[:, None] > o[None, :]
    m0 = (0 + o) < L * 3
    m1 = (16 + o) < L * 3
    m2 = (32 + o) < L * 3

    A00 = _dot_fp32_hilo(k0, tl.trans(k0))
    A00 = tl.where(strict_lt & m0[:, None] & m0[None, :], A00 * b0[:, None] * tl.exp(tl.minimum(G0[:, None] - G0[None, :], 0.0)), 0.0)
    A11 = _dot_fp32_hilo(k1, tl.trans(k1))
    A11 = tl.where(strict_lt & m1[:, None] & m1[None, :], A11 * b1[:, None] * tl.exp(tl.minimum(G1[:, None] - G1[None, :], 0.0)), 0.0)
    A22 = _dot_fp32_hilo(k2, tl.trans(k2))
    A22 = tl.where(strict_lt & m2[:, None] & m2[None, :], A22 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G2[None, :], 0.0)), 0.0)
    A10 = _dot_fp32_hilo(k1, tl.trans(k0))
    A10 = tl.where(m1[:, None] & m0[None, :], A10 * b1[:, None] * tl.exp(tl.minimum(G1[:, None] - G0[None, :], 0.0)), 0.0)
    A20 = _dot_fp32_hilo(k2, tl.trans(k0))
    A20 = tl.where(m2[:, None] & m0[None, :], A20 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G0[None, :], 0.0)), 0.0)
    A21 = _dot_fp32_hilo(k2, tl.trans(k1))
    A21 = tl.where(m2[:, None] & m1[None, :], A21 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G1[None, :], 0.0)), 0.0)

    T00 = _solve_tril_16(A00)
    T11 = _solve_tril_16(A11)
    T22 = _solve_tril_16(A22)
    T10 = -_dot_fp32_hilo(T11, _dot_fp32_hilo(A10, T00))
    T21 = -_dot_fp32_hilo(T22, _dot_fp32_hilo(A21, T11))
    T20 = -_dot_fp32_hilo(T22, _dot_fp32_hilo(A20, T00) + _dot_fp32_hilo(A21, T10))

    kw0 = k0 * (b0 * tl.exp(G0))[:, None]
    kw1 = k1 * (b1 * tl.exp(G1))[:, None]
    kw2 = k2 * (b2 * tl.exp(G2))[:, None]
    W0 = _dot_fp32_hilo(T00, kw0)
    W1 = _dot_fp32_hilo(T10, kw0) + _dot_fp32_hilo(T11, kw1)
    W2 = _dot_fp32_hilo(T20, kw0) + _dot_fp32_hilo(T21, kw1) + _dot_fp32_hilo(T22, kw2)
    w_base = w_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
    tl.store(w_base + (0 + t_idx[:, None]) * K + cols_k[None, :], W0)
    tl.store(w_base + (16 + t_idx[:, None]) * K + cols_k[None, :], W1)
    tl.store(w_base + (32 + t_idx[:, None]) * K + cols_k[None, :], W2)

    v0 = _load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 0, V) * b0[:, None]
    v1 = _load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 16, V) * b1[:, None]
    v2 = _load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 32, V) * b2[:, None]
    U0 = _dot_fp32_hilo(T00, v0)
    U1 = _dot_fp32_hilo(T10, v0) + _dot_fp32_hilo(T11, v1)
    U2 = _dot_fp32_hilo(T20, v0) + _dot_fp32_hilo(T21, v1) + _dot_fp32_hilo(T22, v2)
    cols_v = tl.arange(0, V)
    u_base = u_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)
    tl.store(u_base + (0 + t_idx[:, None]) * V + cols_v[None, :], U0)
    tl.store(u_base + (16 + t_idx[:, None]) * V + cols_v[None, :], U1)
    tl.store(u_base + (32 + t_idx[:, None]) * V + cols_v[None, :], U2)


@triton.jit(do_not_specialize=["T"])
def _gdp_fwd_h_kernel(
    k_norm_buf,
    g_cum_buf,
    w_buf,
    u_buf,
    v_new_buf,
    h_chunks_buf,
    initial_state,
    initial_state_indices,
    has_initial_state,
    stride_init_state,
    layer,
    cu_seqlens,
    chunk_offsets,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_INIT_FLAGS: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    KEEP_FP32: tl.constexpr = False,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    hv = i_nh % HV

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        seq_len = eos - bos
        NT = tl.cdiv(seq_len, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        seq_len = T
        NT = tl.cdiv(seq_len, BT)
        boh = i_n * NT

    b_h = tl.zeros([BV, K], dtype=tl.float32)

    slot = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_slot = slot >= 0
    load_init = USE_INITIAL_STATE and valid_slot
    if HAS_INIT_FLAGS:
        load_init = load_init and (tl.load(has_initial_state + i_n).to(tl.int1))

    v_rows = i_v * BV + tl.arange(0, BV)
    k_cols = tl.arange(0, K)
    v_mask = v_rows < V

    if load_init:
        h0_ptr = initial_state + slot * stride_init_state + hv * V * K + v_rows[:, None] * K + k_cols[None, :]
        b_h = tl.load(h0_ptr, mask=v_mask[:, None], other=0.0).to(tl.float32)

    s_idx = tl.arange(0, 16)
    t_idx = tl.arange(0, 16)

    for i_t in range(NT):
        i_c = boh + i_t
        L = tl.minimum(BT, seq_len - i_t * BT)

        # Save entering-chunk state h_chunks[i_c, hv, v_rows, :]
        hc_ptr = h_chunks_buf + (i_c * HV + hv).to(tl.int64) * (V * K) + v_rows[:, None] * K + k_cols[None, :]
        tl.store(hc_ptr, b_h.to(h_chunks_buf.dtype.element_ty), mask=v_mask[:, None])

        G_tok = tl.load(g_cum_buf + (i_c * HV + hv).to(tl.int64) * 16 + t_idx)
        G_end = tl.sum(tl.where(t_idx == (L - 1), G_tok, 0.0), 0)

        w_base = w_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
        u_base = u_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)
        k_base = k_norm_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
        vn_base = v_new_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)

        b_h_bf = b_h.to(tl.bfloat16)
        b_h_next = b_h * tl.exp(G_end)

        for blk in tl.static_range(3):
            m_off = blk * 16
            m = m_off + s_idx
            m_valid = m < (L * 3)

            W = tl.load(w_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
            U = tl.load(u_base + (m_off + s_idx[:, None]) * V + v_rows[None, :], mask=v_mask[None, :], other=0.0).to(tl.float32)
            G_step = _gather_g16(G_tok, m_off)
            decay = tl.where(m_valid, tl.exp(tl.minimum(G_end - G_step, 0.0)), 0.0)
            K_blk = tl.load(k_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
            if KEEP_FP32:
                v_new = tl.where(m_valid[:, None], U - _dot_fp32_hilo(W.to(tl.float32), tl.trans(b_h)), 0.0)
                tl.store(vn_base + (m_off + s_idx[:, None]) * V + v_rows[None, :], v_new.to(v_new_buf.dtype.element_ty), mask=v_mask[None, :])
                K_dec = K_blk.to(tl.float32) * decay[:, None]
                b_h_next += _dot_fp32_hilo(tl.trans(v_new), K_dec)
            else:
                v_new = tl.where(m_valid[:, None], U - tl.dot(W, tl.trans(b_h_bf)), 0.0)
                tl.store(vn_base + (m_off + s_idx[:, None]) * V + v_rows[None, :], v_new.to(tl.bfloat16), mask=v_mask[None, :])
                K_dec = (K_blk.to(tl.float32) * decay[:, None]).to(tl.bfloat16)
                b_h_next += tl.dot(tl.trans(v_new.to(tl.bfloat16)), K_dec)

        b_h = b_h_next

    if INPLACE_UPDATE and valid_slot:
        element = hv * V * K + v_rows[:, None] * K + k_cols[None, :]
        ht_ptr = initial_state + slot * stride_init_state + element
        _store_gdp_state(ht_ptr, b_h, element, slot, layer, v_mask[:, None])


@triton.jit(do_not_specialize=["T"])
def _gdp_fwd_o_kernel(
    q_norm_buf,
    k_norm_buf,
    g_cum_buf,
    v_new_buf,
    h_chunks_buf,
    o_ptr,
    cu_seqlens,
    chunk_indices,
    stride_ot, stride_oh,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    KEEP_FP32: tl.constexpr = False,
):
    i_c = tl.program_id(0)
    i_nh = tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
        hv = i_nh % HV
    else:
        i_n = i_nh // HV
        hv = i_nh % HV
        i_t = i_c
        bos = i_n.to(tl.int64) * T
        seq_len = T
    tok_start = bos + i_t * BT
    L = tl.minimum(BT, seq_len - i_t * BT)
    if L <= 0:
        return

    t_idx = tl.arange(0, 16)
    s_idx = tl.arange(0, 16)
    k_cols = tl.arange(0, K)
    v_cols = tl.arange(0, V)
    t_valid = t_idx < L

    qn = tl.load(q_norm_buf + (i_c * HV + hv).to(tl.int64) * (16 * K) + t_idx[:, None] * K + k_cols[None, :])
    G_tok = tl.load(g_cum_buf + (i_c * HV + hv).to(tl.int64) * 16 + t_idx)
    h_chunk = tl.load(h_chunks_buf + (i_c * HV + hv).to(tl.int64) * (V * K) + v_cols[:, None] * K + k_cols[None, :])

    if KEEP_FP32:
        q_dec = qn.to(tl.float32) * tl.exp(G_tok)[:, None]
        acc = _dot_fp32_hilo(q_dec, tl.trans(h_chunk.to(tl.float32)))
    else:
        q_dec = (qn.to(tl.float32) * tl.exp(G_tok)[:, None]).to(tl.bfloat16)
        acc = tl.dot(q_dec, tl.trans(h_chunk.to(tl.bfloat16)))

    k_base = k_norm_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
    vn_base = v_new_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)

    for blk in tl.static_range(3):
        m_off = blk * 16
        m = m_off + s_idx
        t_step = m // 3
        causal = (t_step[None, :] <= t_idx[:, None]) & (m[None, :] < L * 3) & t_valid[:, None]
        K_blk = tl.load(k_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
        V_blk = tl.load(vn_base + (m_off + s_idx[:, None]) * V + v_cols[None, :])
        G_step = _gather_g16(G_tok, m_off)
        decay = tl.exp(tl.minimum(G_tok[:, None] - G_step[None, :], 0.0))
        if KEEP_FP32:
            qk = _dot_fp32_hilo(qn.to(tl.float32), tl.trans(K_blk.to(tl.float32)))
            attn = tl.where(causal, qk * decay, 0.0)
            acc += _dot_fp32_hilo(attn, V_blk.to(tl.float32))
        else:
            qk = tl.dot(qn, tl.trans(K_blk))
            attn = tl.where(causal, qk * decay, 0.0).to(tl.bfloat16)
            acc += tl.dot(attn, V_blk)

    o_ptrs = o_ptr + (tok_start + t_idx[:, None]).to(tl.int64) * stride_ot + hv * stride_oh + v_cols[None, :]
    tl.store(o_ptrs, acc.to(tl.bfloat16), mask=t_valid[:, None])


@triton.jit(do_not_specialize=["T"])
def _gdp_fwd_ho_hilo_kernel(
    q_norm_buf,
    k_norm_buf,
    g_cum_buf,
    w_buf,
    u_buf,
    h_chunks_buf,
    o_ptr,
    initial_state,
    initial_state_indices,
    has_initial_state,
    stride_init_state,
    layer,
    stride_ot, stride_oh,
    cu_seqlens,
    chunk_offsets,
    T,
    SAVE_STRIDE,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_INIT_FLAGS: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_H_CHUNKS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """High-precision Stage 2+3 keeping FP32 state/intermediates via RN hi+lo BF16 Tensor Core dots."""
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    hv = i_nh % HV

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
        NT = tl.cdiv(seq_len, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n.to(tl.int64) * T
        seq_len = T
        NT = tl.cdiv(seq_len, BT)
        boh = i_n.to(tl.int64) * NT

    b_h = tl.zeros([BV, K], dtype=tl.float32)

    slot = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_slot = slot >= 0
    load_init = USE_INITIAL_STATE and valid_slot
    if HAS_INIT_FLAGS:
        load_init = load_init and (tl.load(has_initial_state + i_n).to(tl.int1))

    v_rows = i_v * BV + tl.arange(0, BV)
    k_cols = tl.arange(0, K)
    v_mask = v_rows < V

    if load_init:
        h0_ptr = initial_state + slot * stride_init_state + hv * V * K + v_rows[:, None] * K + k_cols[None, :]
        b_h = tl.load(h0_ptr, mask=v_mask[:, None], other=0.0).to(tl.float32)

    s_idx = tl.arange(0, 16)
    t_idx = tl.arange(0, 16)

    for i_t in range(NT):
        i_c = boh + i_t
        tok_start = bos + i_t * BT
        L = tl.minimum(BT, seq_len - i_t * BT)
        t_valid = t_idx < L

        if SAVE_H_CHUNKS and (i_t % SAVE_STRIDE) == 0:
            hc_ptr = h_chunks_buf + (i_c * HV + hv).to(tl.int64) * (V * K) + v_rows[:, None] * K + k_cols[None, :]
            tl.store(hc_ptr, b_h, mask=v_mask[:, None])

        G_tok = tl.load(g_cum_buf + (i_c * HV + hv).to(tl.int64) * 16 + t_idx)
        G_end = tl.sum(tl.where(t_idx == (L - 1), G_tok, 0.0), 0)
        qn = tl.load(q_norm_buf + (i_c * HV + hv).to(tl.int64) * (16 * K) + t_idx[:, None] * K + k_cols[None, :])

        q_dec = qn * tl.exp(G_tok)[:, None]
        acc = _dot_fp32_hilo(q_dec, tl.trans(b_h))
        b_h_next = b_h * tl.exp(G_end)

        w_base = w_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
        u_base = u_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)
        k_base = k_norm_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)

        for blk in tl.static_range(3):
            m_off = blk * 16
            m = m_off + s_idx
            m_valid = m < (L * 3)
            t_step = m // 3

            W = tl.load(w_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
            U = tl.load(u_base + (m_off + s_idx[:, None]) * V + v_rows[None, :], mask=v_mask[None, :], other=0.0)
            v_new = tl.where(m_valid[:, None], U - _dot_fp32_hilo(W, tl.trans(b_h)), 0.0)

            K_blk = tl.load(k_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
            G_step = _gather_g16(G_tok, m_off)
            decay_h = tl.where(m_valid, tl.exp(tl.minimum(G_end - G_step, 0.0)), 0.0)
            b_h_next += _dot_fp32_hilo(tl.trans(v_new), K_blk * decay_h[:, None])

            causal = (t_step[None, :] <= t_idx[:, None]) & m_valid[None, :] & t_valid[:, None]
            decay_o = tl.exp(tl.minimum(G_tok[:, None] - G_step[None, :], 0.0))
            qk = _dot_fp32_hilo(qn, tl.trans(K_blk))
            attn = tl.where(causal, qk * decay_o, 0.0)
            acc += _dot_fp32_hilo(attn, v_new)

        o_ptrs = o_ptr + (tok_start + t_idx[:, None]).to(tl.int64) * stride_ot + hv * stride_oh + v_rows[None, :]
        tl.store(o_ptrs, acc.to(tl.bfloat16), mask=t_valid[:, None] & v_mask[None, :])
        b_h = b_h_next

    if INPLACE_UPDATE and valid_slot:
        element = hv * V * K + v_rows[:, None] * K + k_cols[None, :]
        ht_ptr = initial_state + slot * stride_init_state + element
        _store_gdp_state(ht_ptr, b_h, element, slot, layer, v_mask[:, None])


@triton.jit(do_not_specialize=["T"])
def _gdp_intra_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    cu_seqlens,
    chunk_indices,
    q_norm_buf,
    k_norm_buf,
    g_cum_buf,
    w_buf,
    u_buf,
    stride_qt, stride_qh,
    stride_kt, stride_kh, stride_ku,
    stride_vt, stride_vh, stride_vu,
    stride_gt, stride_gh,
    stride_bt, stride_bh, stride_bu,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    G_REP: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """GQA-shared Stage 1: computes q_norm, k_norm, and K@K^T once per GQA Q/K head."""
    i_c = tl.program_id(0)
    head = tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
    else:
        i_t = i_c
        bos = tl.cast(0, tl.int64)
        seq_len = T
    tok_start = bos + i_t * BT
    L = tl.minimum(BT, seq_len - i_t * BT)
    if L <= 0:
        return

    t_idx = tl.arange(0, 16)
    t_valid = t_idx < L
    cols_k = tl.arange(0, K)
    cols_v = tl.arange(0, V)

    qf = tl.load(
        q_ptr + (tok_start + t_idx[:, None]).to(tl.int64) * stride_qt + head * stride_qh + cols_k[None, :],
        mask=t_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6) * SCALE
    qn = tl.where(t_valid[:, None], qf * q_inv[:, None], 0.0).to(tl.bfloat16)
    tl.store(q_norm_buf + (i_c * H + head).to(tl.int64) * (16 * K) + t_idx[:, None] * K + cols_k[None, :], qn)

    k0 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 0, K)
    k1 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 16, K)
    k2 = _load_k_block(k_ptr, tok_start, head, L, stride_kt, stride_kh, stride_ku, 32, K)
    k0_bf = k0.to(tl.bfloat16)
    k1_bf = k1.to(tl.bfloat16)
    k2_bf = k2.to(tl.bfloat16)

    k_base = k_norm_buf + (i_c * H + head).to(tl.int64) * (48 * K)
    tl.store(k_base + (0 + t_idx[:, None]) * K + cols_k[None, :], k0_bf)
    tl.store(k_base + (16 + t_idx[:, None]) * K + cols_k[None, :], k1_bf)
    tl.store(k_base + (32 + t_idx[:, None]) * K + cols_k[None, :], k2_bf)

    KK00 = tl.dot(k0_bf, tl.trans(k0_bf))
    KK11 = tl.dot(k1_bf, tl.trans(k1_bf))
    KK22 = tl.dot(k2_bf, tl.trans(k2_bf))
    KK10 = tl.dot(k1_bf, tl.trans(k0_bf))
    KK20 = tl.dot(k2_bf, tl.trans(k0_bf))
    KK21 = tl.dot(k2_bf, tl.trans(k1_bf))

    o = tl.arange(0, 16)
    strict_lt = o[:, None] > o[None, :]
    m0 = (0 + o) < L * 3
    m1 = (16 + o) < L * 3
    m2 = (32 + o) < L * 3

    for g_i in tl.static_range(G_REP):
        hv = head * G_REP + g_i
        g_tok = tl.load(
            g_ptr + (tok_start + t_idx).to(tl.int64) * stride_gt + hv * stride_gh,
            mask=t_valid,
            other=0.0,
        ).to(tl.float32)
        G_tok = tl.where(t_valid, tl.cumsum(g_tok, 0), 0.0)
        tl.store(g_cum_buf + (i_c * HV + hv).to(tl.int64) * 16 + t_idx, G_tok)

        b0 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 0)
        b1 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 16)
        b2 = _load_beta_block(beta_ptr, tok_start, hv, L, stride_bt, stride_bh, stride_bu, 32)
        G0 = _gather_g16(G_tok, 0)
        G1 = _gather_g16(G_tok, 16)
        G2 = _gather_g16(G_tok, 32)

        A00 = tl.where(strict_lt & m0[:, None] & m0[None, :], KK00 * b0[:, None] * tl.exp(tl.minimum(G0[:, None] - G0[None, :], 0.0)), 0.0)
        A11 = tl.where(strict_lt & m1[:, None] & m1[None, :], KK11 * b1[:, None] * tl.exp(tl.minimum(G1[:, None] - G1[None, :], 0.0)), 0.0)
        A22 = tl.where(strict_lt & m2[:, None] & m2[None, :], KK22 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G2[None, :], 0.0)), 0.0)
        A10 = tl.where(m1[:, None] & m0[None, :], KK10 * b1[:, None] * tl.exp(tl.minimum(G1[:, None] - G0[None, :], 0.0)), 0.0)
        A20 = tl.where(m2[:, None] & m0[None, :], KK20 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G0[None, :], 0.0)), 0.0)
        A21 = tl.where(m2[:, None] & m1[None, :], KK21 * b2[:, None] * tl.exp(tl.minimum(G2[:, None] - G1[None, :], 0.0)), 0.0)

        T00_bf = _solve_tril_16_neumann(A00).to(tl.bfloat16)
        T11_bf = _solve_tril_16_neumann(A11).to(tl.bfloat16)
        T22_bf = _solve_tril_16_neumann(A22).to(tl.bfloat16)
        T10_bf = (-tl.dot(T11_bf, tl.dot(A10.to(tl.bfloat16), T00_bf).to(tl.bfloat16))).to(tl.bfloat16)
        T21_bf = (-tl.dot(T22_bf, tl.dot(A21.to(tl.bfloat16), T11_bf).to(tl.bfloat16))).to(tl.bfloat16)
        T20_bf = (-tl.dot(T22_bf, (tl.dot(A20.to(tl.bfloat16), T00_bf) + tl.dot(A21.to(tl.bfloat16), T10_bf)).to(tl.bfloat16))).to(tl.bfloat16)

        kw0 = (k0 * (b0 * tl.exp(G0))[:, None]).to(tl.bfloat16)
        kw1 = (k1 * (b1 * tl.exp(G1))[:, None]).to(tl.bfloat16)
        kw2 = (k2 * (b2 * tl.exp(G2))[:, None]).to(tl.bfloat16)
        W0 = tl.dot(T00_bf, kw0)
        W1 = tl.dot(T10_bf, kw0) + tl.dot(T11_bf, kw1)
        W2 = tl.dot(T20_bf, kw0) + tl.dot(T21_bf, kw1) + tl.dot(T22_bf, kw2)

        v0 = (_load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 0, V) * b0[:, None]).to(tl.bfloat16)
        v1 = (_load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 16, V) * b1[:, None]).to(tl.bfloat16)
        v2 = (_load_v_block(v_ptr, tok_start, hv, L, stride_vt, stride_vh, stride_vu, 32, V) * b2[:, None]).to(tl.bfloat16)
        U0 = tl.dot(T00_bf, v0)
        U1 = tl.dot(T10_bf, v0) + tl.dot(T11_bf, v1)
        U2 = tl.dot(T20_bf, v0) + tl.dot(T21_bf, v1) + tl.dot(T22_bf, v2)

        w_base = w_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
        tl.store(w_base + (0 + t_idx[:, None]) * K + cols_k[None, :], W0.to(tl.bfloat16))
        tl.store(w_base + (16 + t_idx[:, None]) * K + cols_k[None, :], W1.to(tl.bfloat16))
        tl.store(w_base + (32 + t_idx[:, None]) * K + cols_k[None, :], W2.to(tl.bfloat16))

        u_base = u_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)
        tl.store(u_base + (0 + t_idx[:, None]) * V + cols_v[None, :], U0.to(tl.bfloat16))
        tl.store(u_base + (16 + t_idx[:, None]) * V + cols_v[None, :], U1.to(tl.bfloat16))
        tl.store(u_base + (32 + t_idx[:, None]) * V + cols_v[None, :], U2.to(tl.bfloat16))


@triton.jit(do_not_specialize=["T"])
def _gdp_fwd_ho_gqa_kernel(
    q_norm_buf,
    k_norm_buf,
    g_cum_buf,
    w_buf,
    u_buf,
    h_chunks_buf,
    o_ptr,
    initial_state,
    initial_state_indices,
    has_initial_state,
    stride_init_state,
    layer,
    stride_ot, stride_oh,
    cu_seqlens,
    chunk_offsets,
    T,
    SAVE_STRIDE,
    H: tl.constexpr,
    HV: tl.constexpr,
    G_REP: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_INIT_FLAGS: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_H_CHUNKS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fused Stage 2 + Stage 3 reading GQA-shared q_norm_buf / k_norm_buf [nt, H, ...]."""
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    hv = i_nh % HV
    head = hv // G_REP

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
        NT = tl.cdiv(seq_len, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n.to(tl.int64) * T
        seq_len = T
        NT = tl.cdiv(seq_len, BT)
        boh = i_n.to(tl.int64) * NT

    b_h = tl.zeros([BV, K], dtype=tl.float32)

    slot = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_slot = slot >= 0
    load_init = USE_INITIAL_STATE and valid_slot
    if HAS_INIT_FLAGS:
        load_init = load_init and (tl.load(has_initial_state + i_n).to(tl.int1))

    v_rows = i_v * BV + tl.arange(0, BV)
    k_cols = tl.arange(0, K)
    v_mask = v_rows < V

    if load_init:
        h0_ptr = initial_state + slot * stride_init_state + hv * V * K + v_rows[:, None] * K + k_cols[None, :]
        b_h = tl.load(h0_ptr, mask=v_mask[:, None], other=0.0).to(tl.float32)

    s_idx = tl.arange(0, 16)
    t_idx = tl.arange(0, 16)

    for i_t in range(NT):
        i_c = boh + i_t
        tok_start = bos + i_t * BT
        L = tl.minimum(BT, seq_len - i_t * BT)
        t_valid = t_idx < L

        if SAVE_H_CHUNKS and (i_t % SAVE_STRIDE) == 0:
            hc_ptr = h_chunks_buf + (i_c * HV + hv).to(tl.int64) * (V * K) + v_rows[:, None] * K + k_cols[None, :]
            tl.store(hc_ptr, b_h, mask=v_mask[:, None])

        G_tok = tl.load(g_cum_buf + (i_c * HV + hv).to(tl.int64) * 16 + t_idx)
        G_end = tl.sum(tl.where(t_idx == (L - 1), G_tok, 0.0), 0)
        qn = tl.load(q_norm_buf + (i_c * H + head).to(tl.int64) * (16 * K) + t_idx[:, None] * K + k_cols[None, :])

        b_h_bf = b_h.to(tl.bfloat16)
        q_dec = (qn.to(tl.float32) * tl.exp(G_tok)[:, None]).to(tl.bfloat16)
        acc = tl.dot(q_dec, tl.trans(b_h_bf))
        b_h_next = b_h * tl.exp(G_end)

        w_base = w_buf + (i_c * HV + hv).to(tl.int64) * (48 * K)
        u_base = u_buf + (i_c * HV + hv).to(tl.int64) * (48 * V)
        k_base = k_norm_buf + (i_c * H + head).to(tl.int64) * (48 * K)

        for blk in tl.static_range(3):
            m_off = blk * 16
            m = m_off + s_idx
            m_valid = m < (L * 3)
            t_step = m // 3

            W = tl.load(w_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
            U = tl.load(u_base + (m_off + s_idx[:, None]) * V + v_rows[None, :], mask=v_mask[None, :], other=0.0).to(tl.float32)
            v_new = U - tl.dot(W, tl.trans(b_h_bf))
            v_new_bf = tl.where(m_valid[:, None], v_new, 0.0).to(tl.bfloat16)

            K_blk = tl.load(k_base + (m_off + s_idx[:, None]) * K + k_cols[None, :])
            G_step = _gather_g16(G_tok, m_off)
            decay_h = tl.where(m_valid, tl.exp(tl.minimum(G_end - G_step, 0.0)), 0.0)
            K_dec = (K_blk.to(tl.float32) * decay_h[:, None]).to(tl.bfloat16)
            b_h_next += tl.dot(tl.trans(v_new_bf), K_dec)

            causal = (t_step[None, :] <= t_idx[:, None]) & m_valid[None, :] & t_valid[:, None]
            qk = tl.dot(qn, tl.trans(K_blk))
            decay_o = tl.exp(tl.minimum(G_tok[:, None] - G_step[None, :], 0.0))
            attn = tl.where(causal, qk * decay_o, 0.0).to(tl.bfloat16)
            acc += tl.dot(attn, v_new_bf)

        o_ptrs = o_ptr + (tok_start + t_idx[:, None]).to(tl.int64) * stride_ot + hv * stride_oh + v_rows[None, :]
        tl.store(o_ptrs, acc.to(tl.bfloat16), mask=t_valid[:, None] & v_mask[None, :])
        b_h = b_h_next

    if INPLACE_UPDATE and valid_slot:
        element = hv * V * K + v_rows[:, None] * K + k_cols[None, :]
        ht_ptr = initial_state + slot * stride_init_state + element
        _store_gdp_state(ht_ptr, b_h, element, slot, layer, v_mask[:, None])


@triton.jit(do_not_specialize=["T"])
def _gdp_g_beta_fused_kernel(
    decay_ptr,
    beta_ptr,
    alog_ptr,
    bias_ptr,
    g_out_ptr,
    b_out_ptr,
    sd_t, sd_h,
    sb_t, sb_h, sb_u,
    sal, sdt,
    sg_t, sg_h,
    sbo_t, sbo_h, sbo_u,
    T,
    HV: tl.constexpr,
    HV_PAD: tl.constexpr,
    U: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    h_offs = tl.arange(0, HV_PAD)
    t_mask = t_offs < T
    h_mask = h_offs < HV
    mask = t_mask[:, None] & h_mask[None, :]

    a_neg = -tl.exp(tl.load(alog_ptr + h_offs * sal, mask=h_mask, other=0.0).to(tl.float32))
    bias = tl.load(bias_ptr + h_offs * sdt, mask=h_mask, other=0.0).to(tl.float32)

    dec = tl.load(
        decay_ptr + t_offs[:, None].to(tl.int64) * sd_t + h_offs[None, :] * sd_h,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    x = dec + bias[None, :]
    ex = tl.exp(tl.where(x > 0.0, -x, x))
    sp = tl.where(x > 20.0, x, tl.where(x > 0.0, x + tl.log(1.0 + ex), tl.log(1.0 + ex)))
    g_val = a_neg[None, :] * sp
    tl.store(g_out_ptr + t_offs[:, None].to(tl.int64) * sg_t + h_offs[None, :] * sg_h, g_val, mask=mask)

    for u_i in tl.static_range(U):
        bl = tl.load(
            beta_ptr + t_offs[:, None].to(tl.int64) * sb_t + h_offs[None, :] * sb_h + u_i * sb_u,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            b_out_ptr + t_offs[:, None].to(tl.int64) * sbo_t + h_offs[None, :] * sbo_h + u_i * sbo_u,
            tl.sigmoid(bl),
            mask=mask,
        )


def gdp_g_beta_fused(
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 GDP gate & beta computation:

    `g = -exp(A_log.float()) * softplus(decay.float() + dt_bias.float())`,
    `beta = sigmoid(beta_logits.float())`. CUDA-graph safe, zero host syncs.
    """
    t_total, hv = decay.shape
    u = beta_logits.shape[2]
    assert beta_logits.shape == (t_total, hv, u)
    g_out = torch.empty((t_total, hv), dtype=torch.float32, device=decay.device)
    b_out = torch.empty((t_total, hv, u), dtype=torch.float32, device=decay.device)
    if t_total == 0:
        return g_out, b_out
    block_t = 16
    hv_pad = triton.next_power_of_2(hv)
    _gdp_g_beta_fused_kernel[(triton.cdiv(t_total, block_t),)](
        decay, beta_logits, A_log, dt_bias, g_out, b_out,
        decay.stride(0), decay.stride(1),
        beta_logits.stride(0), beta_logits.stride(1), beta_logits.stride(2),
        A_log.stride(0), dt_bias.stride(0),
        g_out.stride(0), g_out.stride(1),
        b_out.stride(0), b_out.stride(1), b_out.stride(2),
        t_total, HV=hv, HV_PAD=hv_pad, U=u, BLOCK_T=block_t, num_warps=8, num_stages=2,
    )
    return g_out, b_out


def _gdp_prefill_mode() -> str:
    cfg = current()
    if getattr(cfg, "gdn_prefill", "ho") == "triton":
        return "triton3"
    return "ho"


def gdp_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    scale: float | None = None,
    inplace_state: bool = True,
    return_chunk_states: bool = False,
    save_stride_chunks: int = 1,
    stable_numerics: bool | None = None,
    layer: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Native chunked U=3 Householder GDP prefill (without 3x token expansion).

    Args:
        q: `[T, H, K]` BF16
        k: `[T, H, 3, K]` BF16
        v: `[T, HV, 3, V]` BF16
        g: `[T, HV]` FP32 log-decays
        beta: `[T, HV, 3]` FP32 update strengths
        initial_state: optional `[slots, HV, V, K]` FP32 or FP16-SR state pool
        initial_state_indices: optional `[N]` int32 pool slots (`-1` skips)
        has_initial_state: optional `[N]` bool
        cu_seqlens: optional `[N + 1]` int32/int64 cumulative sequence lengths
        stable_numerics: optional override for IEEE FP32 recurrence & intermediates (`current().stable_numerics` if None)
    Returns:
        `out` `[T, HV, V]` BF16 (or `(out, h_chunks)` when `return_chunk_states=True`).
    """
    t_total, h, k_dim = q.shape
    hv, u, v_dim = v.shape[1], v.shape[2], v.shape[3]
    assert u == 3, f"gdp_prefill expects num_householder=3, got {u}"
    assert hv % h == 0
    if scale is None:
        scale = k_dim ** -0.5

    cfg = current()
    use_stable = getattr(cfg, "stable_numerics", True) if stable_numerics is None else bool(stable_numerics)
    buf_dtype = torch.float32 if use_stable else torch.bfloat16

    out = torch.empty((t_total, hv, v_dim), dtype=q.dtype, device=q.device)
    if t_total == 0:
        if return_chunk_states:
            return out, torch.empty((0, hv, v_dim, k_dim), dtype=buf_dtype, device=q.device)
        return out

    is_varlen = cu_seqlens is not None
    if is_varlen:
        n_seqs = cu_seqlens.numel() - 1
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, int(BT))
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, int(BT))
        nt = chunk_indices.shape[0]
        grid_nh = hv
    else:
        n_seqs = 1
        nt = triton.cdiv(t_total, int(BT))
        chunk_indices = q.new_empty((0, 2), dtype=torch.int32)
        chunk_offsets = q.new_empty((0,), dtype=torch.int64)
        grid_nh = n_seqs * hv

    dev = q.device
    capturing = torch.cuda.is_current_stream_capturing()
    dummy_state, dummy_indices, dummy_hc = _gdp_dummies(dev, n_seqs, capturing)

    if initial_state is None:
        initial_state = dummy_state
        initial_state_indices = dummy_indices
        use_init = False
        inplace_state = False
    else:
        use_init = True
        if initial_state_indices is None:
            initial_state_indices = torch.arange(n_seqs, dtype=torch.int32, device=dev)

    chunk_dtype = torch.float32 if initial_state.dtype == torch.float16 else buf_dtype
    mode = _gdp_prefill_mode()
    bv = min(32, triton.next_power_of_2(v_dim))

    if mode == "ho" and not use_stable:
        g_rep = hv // h
        q_norm_buf, k_norm_buf, g_cum_buf, w_buf, u_buf = _alloc_gdp_workspaces(
            dev,
            (
                ((nt, h, 16, k_dim), torch.bfloat16),
                ((nt, h, 48, k_dim), torch.bfloat16),
                ((nt, hv, 16), torch.float32),
                ((nt, hv, 48, k_dim), torch.bfloat16),
                ((nt, hv, 48, v_dim), torch.bfloat16),
            ),
            capturing,
        )

        _gdp_intra_gqa_kernel[(nt, h)](
            q, k, v, g, beta,
            cu_seqlens if is_varlen else chunk_indices,
            chunk_indices,
            q_norm_buf, k_norm_buf, g_cum_buf, w_buf, u_buf,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            g.stride(0), g.stride(1),
            beta.stride(0), beta.stride(1), beta.stride(2),
            t_total, H=h, HV=hv, G_REP=g_rep, K=k_dim, V=v_dim, SCALE=float(scale),
            IS_VARLEN=is_varlen, num_warps=4, num_stages=2,
        )

        h_chunks_buf = (
            torch.empty((nt, hv, v_dim, k_dim), dtype=chunk_dtype, device=dev)
            if return_chunk_states
            else dummy_hc
        )
        _gdp_fwd_ho_gqa_kernel[(triton.cdiv(v_dim, bv), n_seqs * hv)](
            q_norm_buf, k_norm_buf, g_cum_buf, w_buf, u_buf, h_chunks_buf, out,
            initial_state, initial_state_indices,
            has_initial_state if has_initial_state is not None else initial_state_indices,
            initial_state.stride(0), layer,
            out.stride(0), out.stride(1),
            cu_seqlens if is_varlen else chunk_indices,
            chunk_offsets,
            t_total, save_stride_chunks, H=h, HV=hv, G_REP=g_rep, K=k_dim, V=v_dim, BV=bv,
            USE_INITIAL_STATE=use_init,
            HAS_INIT_FLAGS=has_initial_state is not None,
            INPLACE_UPDATE=inplace_state,
            SAVE_H_CHUNKS=return_chunk_states,
            IS_VARLEN=is_varlen,
            num_warps=4, num_stages=3,
        )
        return (out, h_chunks_buf) if return_chunk_states else out

    ws_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
        ((nt, hv, 16, k_dim), buf_dtype),
        ((nt, hv, 48, k_dim), buf_dtype),
        ((nt, hv, 16), torch.float32),
        ((nt, hv, 48, k_dim), buf_dtype),
        ((nt, hv, 48, v_dim), buf_dtype),
    )
    if mode != "ho":
        ws_specs = ws_specs + (((nt, hv, 48, v_dim), buf_dtype),)
        if not return_chunk_states:
            ws_specs = ws_specs + (((nt, hv, v_dim, k_dim), buf_dtype),)
    ws = _alloc_gdp_workspaces(dev, ws_specs, capturing)
    q_norm_buf, k_norm_buf, g_cum_buf, w_buf, u_buf = ws[:5]

    intra_kernel = _gdp_intra_hilo_kernel if use_stable else _gdp_intra_kernel
    intra_kernel[(nt, grid_nh)](
        q, k, v, g, beta,
        cu_seqlens if is_varlen else chunk_indices,
        chunk_indices,
        q_norm_buf, k_norm_buf, g_cum_buf, w_buf, u_buf,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        g.stride(0), g.stride(1),
        beta.stride(0), beta.stride(1), beta.stride(2),
        t_total, H=h, HV=hv, K=k_dim, V=v_dim, SCALE=float(scale),
        IS_VARLEN=is_varlen, num_warps=4, num_stages=2,
    )

    if mode == "ho":
        h_chunks_buf = (
            torch.empty((nt, hv, v_dim, k_dim), dtype=chunk_dtype, device=dev)
            if return_chunk_states
            else (dummy_hc.view(torch.float32) if buf_dtype == torch.float32 else dummy_hc)
        )
        _gdp_fwd_ho_hilo_kernel[(triton.cdiv(v_dim, bv), n_seqs * hv)](
            q_norm_buf, k_norm_buf, g_cum_buf, w_buf, u_buf, h_chunks_buf, out,
            initial_state, initial_state_indices,
            has_initial_state if has_initial_state is not None else initial_state_indices,
            initial_state.stride(0), layer,
            out.stride(0), out.stride(1),
            cu_seqlens if is_varlen else chunk_indices,
            chunk_offsets,
            t_total, save_stride_chunks, HV=hv, K=k_dim, V=v_dim, BV=bv,
            USE_INITIAL_STATE=use_init,
            HAS_INIT_FLAGS=has_initial_state is not None,
            INPLACE_UPDATE=inplace_state,
            SAVE_H_CHUNKS=return_chunk_states,
            IS_VARLEN=is_varlen,
            num_warps=4, num_stages=2,
        )
        return (out, h_chunks_buf) if return_chunk_states else out

    v_new_buf = ws[5]
    h_chunks_buf = (
        torch.empty((nt, hv, v_dim, k_dim), dtype=chunk_dtype, device=dev)
        if return_chunk_states
        else ws[6]
    )

    _gdp_fwd_h_kernel[(triton.cdiv(v_dim, bv), n_seqs * hv)](
        k_norm_buf, g_cum_buf, w_buf, u_buf, v_new_buf, h_chunks_buf,
        initial_state, initial_state_indices,
        has_initial_state if has_initial_state is not None else initial_state_indices,
        initial_state.stride(0), layer,
        cu_seqlens if is_varlen else chunk_indices,
        chunk_offsets,
        t_total, HV=hv, K=k_dim, V=v_dim, BV=bv,
        USE_INITIAL_STATE=use_init,
        HAS_INIT_FLAGS=has_initial_state is not None,
        INPLACE_UPDATE=inplace_state,
        IS_VARLEN=is_varlen,
        KEEP_FP32=use_stable,
        num_warps=4, num_stages=2,
    )

    _gdp_fwd_o_kernel[(nt, grid_nh)](
        q_norm_buf, k_norm_buf, g_cum_buf, v_new_buf, h_chunks_buf, out,
        cu_seqlens if is_varlen else chunk_indices,
        chunk_indices,
        out.stride(0), out.stride(1),
        t_total, HV=hv, K=k_dim, V=v_dim,
        IS_VARLEN=is_varlen, KEEP_FP32=use_stable, num_warps=4, num_stages=2,
    )

    return (out, h_chunks_buf) if return_chunk_states else out
