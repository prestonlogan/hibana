"""Native GB10 (SM 12.1) kernels for NemoChonk Sparse MQA Attention (K7).

Geometry: H_q=16, H_kv=1, D=256, NoPE (no RoPE), scale=1/16, topk=2048.

Supports:
1. Target FP8 528-byte packed KV cache:
   [K0_e4m3(128) | K1_e4m3(128) | V0_e4m3(128) | V1_e4m3(128) | sk0, sk1, sv0, sv1 (4x fp32)]
   - Fused KV quantize + scatter into [N_pages, page_size, 528] uint8 pool.
   - CUDA-graph safe Split-K direct FP8 Tensor-Core attention for Decode / Verify
     (both "selecting" via topk_indices and "dense" via causal page table when L <= 2048).
   - Direct zero-workspace FP8 Tensor-Core Prefill (Triton tl.dot) directly over 528B packed
     FP8 KV cache for both dense (L <= 2048) and sparse (L > 2048).
2. MTP BF16 Sparse MQA:
   - Reads/writes standard [N_pages, page_size, 1, 256] BF16 K/V pools using the same
     Tensor-Core Split-K kernel (for L <= 2048 and L > 2048), CUDA-graph safe.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch
import triton
import triton.language as tl

from hibana.kernels.builds import load_cuda_extension

FP8_ROW_BYTES = 528
NUM_Q_HEADS = 16
HEAD_DIM = 256
SM_SCALE = HEAD_DIM ** -0.5  # 1/16
_LOG2E = 1.4426950408889634

_SRC = Path(__file__).resolve().parent / "csrc" / "sparse_mqa.cu"
_SPLITK_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_SPLITK_RETIRED: list[tuple[torch.Tensor, torch.Tensor]] = []


@functools.cache
def _module():
    return load_cuda_extension("hibana_sparse_mqa", _SRC)


def verify_splits(rows: int, sms: int = 48, *, occupancy: int = 2) -> int:
    """Choose Split-K factor for `rows` queries on GB10 (48 SMs; 2 blocks/SM for FP8, 1 for BF16)."""
    if rows <= 0:
        return 1
    slots = max(1, sms * occupancy)
    if rows >= slots and rows % sms == 0:
        return 1
    if occupancy <= 1:
        if rows >= sms:
            return 1
        return min(range(1, sms + 1), key=lambda s: (-(-rows * s // sms) / s, s))
    max_s = min(16, max(1, (2 * slots) // rows)) if rows >= 16 else min(24, max(1, slots // rows))
    if max_s <= 1:
        return 1

    def _cost(s: int) -> tuple[float, int]:
        c_max = -(-rows * s // sms)
        sm_time = (c_max // 2) * 1.85 + (c_max % 2)
        return (sm_time / s + 0.008 * (s - 1) * (rows / sms), s)

    return min(range(1, max_s + 1), key=_cost)


def alloc_splitk_workspace(
    max_rows: int,
    splits: int,
    heads: int = NUM_Q_HEADS,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate static (mid_out, mid_lse) buffers for CUDA-graph Split-K attention."""
    mid_out = torch.empty((max_rows, splits, heads, HEAD_DIM), dtype=torch.float32, device=device)
    mid_lse = torch.empty((max_rows, splits, heads), dtype=torch.float32, device=device)
    return mid_out, mid_lse


def _splitk_workspace(device: torch.device, rows: int, splits: int, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if splits <= 1:
        # Dummy 1-element tensors when splits == 1 (never written).
        mo, ml = _SPLITK_WORKSPACE.get(device, (None, None))
        if mo is None:
            mo = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=device)
            ml = torch.empty((1, 1, 1), dtype=torch.float32, device=device)
            if not capturing:
                _SPLITK_WORKSPACE[device] = (mo, ml)
        return mo, ml
    mo, ml = _SPLITK_WORKSPACE.get(device, (None, None))
    need_o = rows * splits * heads * HEAD_DIM
    need_l = rows * splits * heads
    if mo is None or mo.numel() < need_o or ml.numel() < need_l:
        if capturing:
            return (
                torch.empty((rows, splits, heads, HEAD_DIM), dtype=torch.float32, device=device),
                torch.empty((rows, splits, heads), dtype=torch.float32, device=device),
            )
        if mo is not None:
            _SPLITK_RETIRED.append((mo, ml))  # a captured graph may still hold its address
        mo = torch.empty((max(rows, 16), max(splits, 16), heads, HEAD_DIM), dtype=torch.float32, device=device)
        ml = torch.empty((max(rows, 16), max(splits, 16), heads), dtype=torch.float32, device=device)
        _SPLITK_WORKSPACE[device] = (mo, ml)
    return (
        mo.view(-1)[:need_o].view(rows, splits, heads, HEAD_DIM),
        ml.view(-1)[:need_l].view(rows, splits, heads),
    )


# -----------------------------------------------------------------------------
# KV Cache Writers
# -----------------------------------------------------------------------------

def _as_int32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def _as_stride1_kv(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) == 1 and (t.dim() == 2 or (t.dim() == 3 and t.size(1) == 1) or t.is_contiguous()):
        return t
    return t.contiguous()


def write_fp8_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Fused quantize (4x128 UE8M0 FP8) + scatter into paged 528B uint8 pool.

    Supports [N_pages, page_size, 528], [N_pages, page_size, 1, 528], or [N_pages, 528].
    Negative slots are skipped cleanly (CUDA-graph safe).
    """
    _module().write_fp8_kv_528(
        _as_stride1_kv(key),
        _as_stride1_kv(value),
        kv_cache,
        slots if slots.is_contiguous() else slots.contiguous(),
    )


def write_bf16_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Fused BF16 KV scatter into paged [N_pages, page_size, 1, 256] pools (MTP).

    Negative slots are skipped cleanly (CUDA-graph safe).
    """
    _module().write_bf16_kv(
        _as_stride1_kv(key),
        _as_stride1_kv(value),
        k_pool,
        v_pool,
        slots if slots.is_contiguous() else slots.contiguous(),
    )


# -----------------------------------------------------------------------------
# Decode / Verify Split-K Tensor-Core Sparse & Dense Attention (CUDA-Graph Safe)
# -----------------------------------------------------------------------------

_TOPK_KIND_MAP = {"pages": 0, "local": 1}


def _run_splitk(
    q: torch.Tensor,
    *,
    fp8_cache: torch.Tensor | None = None,
    k_pool: torch.Tensor | None = None,
    v_pool: torch.Tensor | None = None,
    topk_indices: torch.Tensor | None = None,
    topk_kind: str = "pages",
    kv_indices: torch.Tensor | None = None,
    kv_indptr: torch.Tensor | None = None,
    row_seq: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    sm_scale: float = SM_SCALE,
    splits: int | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if q.stride(-1) != 1:
        q = q.contiguous()
    rows, heads, dim = q.shape
    assert dim == HEAD_DIM and heads <= NUM_Q_HEADS
    if out is None:
        out = torch.empty((rows, heads, dim), dtype=q.dtype, device=q.device)
    if rows == 0:
        return out

    if splits is None:
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = verify_splits(rows, sms, occupancy=2 if fp8_cache is not None else 1)

    if workspace is not None:
        mid_out, mid_lse = workspace
        assert mid_out.shape[0] >= rows and mid_out.shape[1] >= splits
        assert mid_lse.shape[0] >= rows and mid_lse.shape[1] >= splits
    else:
        mid_out, mid_lse = _splitk_workspace(q.device, rows, splits, heads)

    kind_id = _TOPK_KIND_MAP[topk_kind]
    if topk_indices is not None:
        topk_indices = _as_int32_contig(topk_indices)
        if kind_id == 1:
            assert kv_indices is not None and kv_indptr is not None and row_seq is not None
            kv_indices = _as_int32_contig(kv_indices)
            kv_indptr = _as_int32_contig(kv_indptr)
    else:
        assert kv_indices is not None and kv_indptr is not None and row_seq is not None and positions is not None
        kv_indices = _as_int32_contig(kv_indices)
        kv_indptr = _as_int32_contig(kv_indptr)

    _module().sparse_mqa_fwd(
        q, fp8_cache, k_pool, v_pool, topk_indices, kv_indices, kv_indptr,
        row_seq, positions, mid_out, mid_lse, out, float(sm_scale), int(splits), int(kind_id),
    )
    return out


def sparse_mqa_decode_fp8(q: torch.Tensor, kv_cache: torch.Tensor, **kwargs) -> torch.Tensor:
    """CUDA-graph safe Decode / Verify Split-K direct FP8 attention over 528B KV pool."""
    return _run_splitk(q, fp8_cache=kv_cache, **kwargs)


def sparse_mqa_decode_bf16(q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor, **kwargs) -> torch.Tensor:
    """CUDA-graph safe Decode / Verify Split-K BF16 attention over MTP [N_pages, page_size, 1, 256] pools."""
    return _run_splitk(q, k_pool=k_pool, v_pool=v_pool, **kwargs)


# -----------------------------------------------------------------------------
# Prefill Tensor-Core H_q=16 MQA (Triton tl.dot) over the FP8 528B Pool
# -----------------------------------------------------------------------------

@triton.jit
def _sparse_mqa_prefill_fp8_kernel(
    q_ptr,
    cache_ptr,
    topk_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    row_seq_ptr,
    out_ptr,
    sq_t, sq_h,
    sc_p, sc_o,
    si_t,
    so_t, so_h,
    page_size,
    sm_scale_log2,
    topk_width,
    kv_total_len,
    H_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_DIM: tl.constexpr,
    TOPK_KIND: tl.constexpr,
    PAGE_SIZE_ONE: tl.constexpr,
):
    """Direct FP8 sparse MQA prefill over 528B [K0(128)|K1(128)|V0(128)|V1(128)|scales(4xf32)] cache."""
    cur_q = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, H_Q)
    offs_d = tl.arange(0, HALF_DIM)

    q_row = q_ptr + cur_q * sq_t + offs_h[:, None] * sq_h
    q0 = tl.load(q_row + offs_d[None, :]).to(tl.bfloat16)
    q1 = tl.load(q_row + HALF_DIM + offs_d[None, :]).to(tl.bfloat16)

    kv_base = 0
    if TOPK_KIND == 1:
        seq = tl.load(row_seq_ptr + cur_q)
        kv_base = tl.load(kv_indptr_ptr + seq)

    e_max = tl.full([H_Q], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([H_Q], dtype=tl.float32)
    acc0 = tl.zeros([H_Q, HALF_DIM], dtype=tl.float32)
    acc1 = tl.zeros([H_Q, HALF_DIM], dtype=tl.float32)

    fp8_base = cache_ptr.to(tl.pointer_type(tl.float8e4nv))
    f32_base = cache_ptr.to(tl.pointer_type(tl.float32))
    idx_row = topk_ptr + cur_q * si_t
    offs_n = tl.arange(0, BLOCK_N)

    for n0 in range(0, topk_width, BLOCK_N):
        cur = n0 + offs_n
        mask_n = cur < topk_width
        idx = tl.load(idx_row + cur, mask=mask_n, other=-1)
        if TOPK_KIND == 0:
            valid = mask_n & (idx >= 0)
            slots = idx.to(tl.int64)
        else:
            k_pos = idx + kv_base
            in_k = mask_n & (idx >= 0) & (k_pos >= 0) & (k_pos < kv_total_len)
            slots = tl.load(kv_indices_ptr + tl.where(in_k, k_pos, 0), mask=in_k, other=-1).to(tl.int64)
            valid = in_k & (slots >= 0)

        if tl.max(valid.to(tl.int32), axis=0) > 0:
            safe_slots = tl.where(valid, slots, 0)
            if PAGE_SIZE_ONE:
                byte_off = safe_slots * sc_p
            else:
                pg = safe_slots // page_size
                off = safe_slots % page_size
                byte_off = pg * sc_p + off * sc_o
            f32_off = byte_off >> 2

            k0_f8 = tl.load(fp8_base + byte_off[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
            k1_f8 = tl.load(fp8_base + byte_off[:, None] + HALF_DIM + offs_d[None, :], mask=valid[:, None], other=0.0)
            sk0 = tl.load(f32_base + f32_off + 128, mask=valid, other=0.0)
            sk1 = tl.load(f32_base + f32_off + 129, mask=valid, other=0.0)

            qk0 = tl.dot(q0, tl.trans(k0_f8).to(tl.bfloat16)) * sk0[None, :]
            qk1 = tl.dot(q1, tl.trans(k1_f8).to(tl.bfloat16)) * sk1[None, :]
            qk = tl.where(valid[None, :], (qk0 + qk1) * sm_scale_log2, -float("inf"))

            tile_max = tl.max(qk, axis=1)
            n_max = tl.maximum(e_max, tile_max)
            safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
            alpha = tl.where(e_max == -float("inf"), 0.0, tl.exp2(e_max - safe_max))
            p = tl.where(valid[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
            e_sum = e_sum * alpha + tl.sum(p, axis=1)
            e_max = n_max

            v0_f8 = tl.load(fp8_base + byte_off[:, None] + 256 + offs_d[None, :], mask=valid[:, None], other=0.0)
            v1_f8 = tl.load(fp8_base + byte_off[:, None] + 384 + offs_d[None, :], mask=valid[:, None], other=0.0)
            sv0 = tl.load(f32_base + f32_off + 130, mask=valid, other=0.0)
            sv1 = tl.load(f32_base + f32_off + 131, mask=valid, other=0.0)
            p0 = (p * sv0[None, :]).to(tl.bfloat16)
            p1 = (p * sv1[None, :]).to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None] + tl.dot(p0, v0_f8.to(tl.bfloat16))
            acc1 = acc1 * alpha[:, None] + tl.dot(p1, v1_f8.to(tl.bfloat16))

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    inv = tl.where(has_valid, 1.0 / e_sum_safe, 0.0)
    out0 = (acc0 * inv[:, None]).to(out_ptr.dtype.element_ty)
    out1 = (acc1 * inv[:, None]).to(out_ptr.dtype.element_ty)
    out_row = out_ptr + cur_q * so_t + offs_h[:, None] * so_h
    tl.store(out_row + offs_d[None, :], out0)
    tl.store(out_row + HALF_DIM + offs_d[None, :], out1)


@triton.jit
def _dense_mqa_prefill_fp8_kernel(
    q_ptr,
    cache_ptr,
    kv_indices_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    positions_ptr,
    out_ptr,
    sq_t, sq_h,
    sc_p, sc_o,
    page_size,
    so_t, so_h,
    sm_scale_log2,
    H_Q: tl.constexpr,
    T_TILE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PAGE_SIZE_ONE: tl.constexpr,
):
    """Causal dense MQA directly over 528B FP8 KV cache."""
    t_block = tl.program_id(0)
    seq = tl.program_id(1)

    q_start = tl.load(qo_indptr_ptr + seq)
    q_end = tl.load(qo_indptr_ptr + seq + 1)
    q_tok0 = q_start + t_block * T_TILE
    if q_tok0 >= q_end:
        return

    kv_start = tl.load(kv_indptr_ptr + seq)
    kv_end = tl.load(kv_indptr_ptr + seq + 1)
    kv_len = kv_end - kv_start

    BLOCK_M: tl.constexpr = T_TILE * H_Q
    offs_m = tl.arange(0, BLOCK_M)
    offs_t = q_tok0 + (offs_m // H_Q)
    offs_h = offs_m % H_Q
    offs_d = tl.arange(0, HALF_DIM)

    q_mask = offs_t < q_end
    q_pos = tl.load(positions_ptr + offs_t, mask=q_mask, other=-1)
    max_pos = tl.max(q_pos, axis=0)
    vis_end = tl.minimum(kv_len, tl.maximum(max_pos + 1, 0))

    q_base = q_ptr + offs_t[:, None].to(tl.int64) * sq_t + offs_h[:, None] * sq_h
    q0 = tl.load(q_base + offs_d[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + HALF_DIM + offs_d[None, :], mask=q_mask[:, None], other=0.0).to(tl.bfloat16)

    e_max = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)

    fp8_base = cache_ptr.to(tl.pointer_type(tl.float8e4nv))
    f32_base = cache_ptr.to(tl.pointer_type(tl.float32))
    offs_n = tl.arange(0, BLOCK_N)
    for n0 in range(0, vis_end, BLOCK_N):
        n = n0 + offs_n
        in_kv = n < vis_end
        slots = tl.load(kv_indices_ptr + kv_start + n, mask=in_kv, other=-1).to(tl.int64)
        valid_kv = in_kv & (slots >= 0)
        safe_slots = tl.where(valid_kv, slots, 0)
        if PAGE_SIZE_ONE:
            byte_off = safe_slots * sc_p
        else:
            pg = safe_slots // page_size
            off = safe_slots % page_size
            byte_off = pg * sc_p + off * sc_o
        f32_off = byte_off >> 2

        k0_f8 = tl.load(fp8_base + byte_off[:, None] + offs_d[None, :], mask=valid_kv[:, None], other=0.0)
        k1_f8 = tl.load(fp8_base + byte_off[:, None] + HALF_DIM + offs_d[None, :], mask=valid_kv[:, None], other=0.0)
        sk0 = tl.load(f32_base + f32_off + 128, mask=valid_kv, other=0.0)
        sk1 = tl.load(f32_base + f32_off + 129, mask=valid_kv, other=0.0)

        qk0 = tl.dot(q0, tl.trans(k0_f8).to(tl.bfloat16)) * sk0[None, :]
        qk1 = tl.dot(q1, tl.trans(k1_f8).to(tl.bfloat16)) * sk1[None, :]
        causal = q_mask[:, None] & valid_kv[None, :] & (n[None, :] <= q_pos[:, None])
        qk = tl.where(causal, (qk0 + qk1) * sm_scale_log2, -float("inf"))

        tile_max = tl.max(qk, axis=1)
        n_max = tl.maximum(e_max, tile_max)
        safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
        alpha = tl.where(e_max == -float("inf"), 0.0, tl.exp2(e_max - safe_max))
        p = tl.where(causal, tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * alpha + tl.sum(p, axis=1)
        e_max = n_max

        v0_f8 = tl.load(fp8_base + byte_off[:, None] + 256 + offs_d[None, :], mask=valid_kv[:, None], other=0.0)
        v1_f8 = tl.load(fp8_base + byte_off[:, None] + 384 + offs_d[None, :], mask=valid_kv[:, None], other=0.0)
        sv0 = tl.load(f32_base + f32_off + 130, mask=valid_kv, other=0.0)
        sv1 = tl.load(f32_base + f32_off + 131, mask=valid_kv, other=0.0)
        p0 = (p * sv0[None, :]).to(tl.bfloat16)
        p1 = (p * sv1[None, :]).to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p0, v0_f8.to(tl.bfloat16))
        acc1 = acc1 * alpha[:, None] + tl.dot(p1, v1_f8.to(tl.bfloat16))

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    inv = tl.where(has_valid, 1.0 / e_sum_safe, 0.0)
    out0 = (acc0 * inv[:, None]).to(out_ptr.dtype.element_ty)
    out1 = (acc1 * inv[:, None]).to(out_ptr.dtype.element_ty)
    out_base = out_ptr + offs_t[:, None].to(tl.int64) * so_t + offs_h[:, None] * so_h
    tl.store(out_base + offs_d[None, :], out0, mask=q_mask[:, None])
    tl.store(out_base + HALF_DIM + offs_d[None, :], out1, mask=q_mask[:, None])


def _qo_indptr_from_row_seq(row_seq: torch.Tensor, num_seqs: int, total_rows: int) -> tuple[torch.Tensor, int]:
    """Compute [B+1] qo_indptr and safe host upper bound max_q_len without CPU sync."""
    counts = torch.zeros(num_seqs, dtype=torch.int32, device=row_seq.device)
    if row_seq.numel() > 0:
        counts.scatter_add_(0, row_seq.to(torch.int64), torch.ones_like(row_seq, dtype=torch.int32))
    qo = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    return qo, total_rows


def sparse_mqa_prefill_fp8(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    *,
    topk_indices: torch.Tensor | None = None,
    topk_kind: str = "local",
    kv_indices: torch.Tensor | None = None,
    kv_indptr: torch.Tensor | None = None,
    row_seq: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    qo_indptr: torch.Tensor | None = None,
    max_q_len: int | None = None,
    sm_scale: float = SM_SCALE,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Variable-length direct FP8 Prefill MQA over 528B FP8 KV pool (zero dequant workspace).

    - Dense mode (`topk_indices is None`, L <= 2048): tiled causal direct-FP8 Tensor-Core MQA.
    - Sparse mode (`topk_indices` provided, L > 2048): direct-FP8 Tensor-Core MQA over
      `topk_kind in ("local", "pages")`.
    """
    if q.stride(-1) != 1:
        q = q.contiguous()
    rows, heads, dim = q.shape
    assert heads == NUM_Q_HEADS and dim == HEAD_DIM
    if out is None:
        out = torch.empty((rows, heads, dim), dtype=q.dtype, device=q.device)
    if rows == 0:
        return out

    cache = kv_cache.squeeze(2) if kv_cache.ndim == 4 else kv_cache
    if cache.stride(-1) != 1:
        cache = cache.contiguous()
    page_size = cache.shape[1] if cache.ndim == 3 else 1
    sc_o = cache.stride(1) if cache.ndim == 3 else 0
    page_size_one = page_size == 1

    if topk_indices is not None:
        assert topk_kind in ("pages", "local"), f"Unsupported topk_kind {topk_kind!r}"
        if topk_kind == "local":
            assert kv_indices is not None
            if kv_indices.shape[0] == 0:
                out.zero_()
                return out
        if rows <= 16:
            return _run_splitk(
                q, fp8_cache=cache, topk_indices=topk_indices, topk_kind=topk_kind,
                kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, sm_scale=sm_scale, out=out,
            )
        if topk_indices.stride(-1) != 1:
            topk_indices = topk_indices.contiguous()
        topk_kind_id = _TOPK_KIND_MAP[topk_kind]
        if topk_kind_id == 1:
            assert row_seq is not None and kv_indptr is not None
            row_seq = _as_int32_contig(row_seq)
            kv_indptr = _as_int32_contig(kv_indptr)
        else:
            row_seq = q if row_seq is None else _as_int32_contig(row_seq)
            kv_indptr = q if kv_indptr is None else _as_int32_contig(kv_indptr)
        kv_indices_arg = q if topk_kind_id == 0 else _as_int32_contig(kv_indices)
        _sparse_mqa_prefill_fp8_kernel[(rows,)](
            q, cache, topk_indices, kv_indices_arg, kv_indptr, row_seq, out,
            q.stride(0), q.stride(1), cache.stride(0), sc_o, topk_indices.stride(0), out.stride(0), out.stride(1),
            page_size, float(sm_scale) * _LOG2E, topk_indices.shape[1],
            0 if topk_kind_id == 0 else kv_indices_arg.shape[0],
            H_Q=NUM_Q_HEADS, BLOCK_N=32, HALF_DIM=HEAD_DIM // 2,
            TOPK_KIND=topk_kind_id, PAGE_SIZE_ONE=page_size_one, num_warps=2, num_stages=1,
        )
        return out

    assert kv_indices is not None and kv_indptr is not None and positions is not None
    kv_indices = _as_int32_contig(kv_indices)
    kv_indptr = _as_int32_contig(kv_indptr)
    l_total = kv_indices.shape[0]
    if l_total == 0:
        out.zero_()
        return out

    num_seqs = kv_indptr.shape[0] - 1
    if qo_indptr is None:
        assert row_seq is not None
        qo_indptr, max_q = _qo_indptr_from_row_seq(row_seq, num_seqs, rows)
    else:
        qo_indptr = _as_int32_contig(qo_indptr)
        max_q = max_q_len if max_q_len is not None else rows
    if max_q == 0:
        out.zero_()
        return out

    t_tile = 2
    _dense_mqa_prefill_fp8_kernel[(triton.cdiv(max_q, t_tile), num_seqs)](
        q, cache, kv_indices, qo_indptr, kv_indptr, positions, out,
        q.stride(0), q.stride(1), cache.stride(0), sc_o, page_size, out.stride(0), out.stride(1),
        float(sm_scale) * _LOG2E,
        H_Q=NUM_Q_HEADS, T_TILE=t_tile, BLOCK_N=32, HALF_DIM=HEAD_DIM // 2,
        PAGE_SIZE_ONE=page_size_one, num_warps=4, num_stages=2,
    )
    return out

