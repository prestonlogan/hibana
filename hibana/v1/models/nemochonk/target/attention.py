"""Sparse multi-query attention without positions: 16 query heads over one key/value head of 256, FP8 with a scale for
every 128 values."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hibana.engine.context import ForwardContext
from hibana.v1.models.nemochonk.target.indexer import Indexer
from hibana.v1.models.nemochonk.target.linear import MxFp8Linear

_GROUP = 128
_LOG2E = 1.4426950408889634


@triton.jit
def _write_fp8_kv_kernel(
    k_ptr, v_ptr, pages_ptr, cache_k_ptr, cache_v_ptr, scales_ptr,
    sk_t, sv_t, sc_p, ss_p,
    HEAD_DIM: tl.constexpr, GROUP: tl.constexpr,
):
    """Quantize K and V [T, 256] into E4M3 with 4 power-of-two FP32 scales [ks0, ks1, vs0, vs1] per page."""
    tok = tl.program_id(0).to(tl.int64)
    page = tl.load(pages_ptr + tok).to(tl.int64)
    if page < 0:
        return
    cols = tl.arange(0, GROUP)
    for g in tl.static_range(HEAD_DIM // GROUP):
        xk = tl.load(k_ptr + tok * sk_t + g * GROUP + cols).to(tl.float32)
        ak = tl.max(tl.abs(xk), axis=0) / 448.0
        sk = ((ak.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        ik = tl.where(sk == 0.0, 0.0, 1.0 / sk)
        qk = tl.clamp(xk * ik, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(cache_k_ptr + page * sc_p + g * GROUP + cols, qk)
        tl.store(scales_ptr + page * ss_p + g, sk)

        xv = tl.load(v_ptr + tok * sv_t + g * GROUP + cols).to(tl.float32)
        av = tl.max(tl.abs(xv), axis=0) / 448.0
        sv = ((av.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        iv = tl.where(sv == 0.0, 0.0, 1.0 / sv)
        qv = tl.clamp(xv * iv, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(cache_v_ptr + page * sc_p + g * GROUP + cols, qv)
        tl.store(scales_ptr + page * ss_p + 2 + g, sv)


@triton.jit
def _mqa_fp8_attn_kernel(
    q_ptr, cache_k_ptr, cache_v_ptr, scales_ptr,
    indices_ptr, table_ptr, base_ptr, pos_ptr, out_ptr,
    sq_t, sq_h, sc_p, ss_p, si_t, so_t, so_h,
    sm_scale_log2, topk_limit,
    N_HEADS: tl.constexpr, GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
    SPARSE: tl.constexpr,
):
    """Exact FP8 block-scaled MQA (16 heads, 1 KV head, dim=256 = 2x128) for both dense and sparse page lists."""
    row = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, N_HEADS)
    offs_g = tl.arange(0, GROUP)
    q0 = tl.load(q_ptr + row * sq_t + offs_h[:, None] * sq_h + offs_g[None, :]).to(tl.bfloat16)
    q1 = tl.load(q_ptr + row * sq_t + offs_h[:, None] * sq_h + (GROUP + offs_g)[None, :]).to(tl.bfloat16)

    if SPARSE:
        loop_end = topk_limit
        idx_row = indices_ptr + row * si_t
        base = tl.zeros((), dtype=tl.int64)
    else:
        loop_end = tl.load(pos_ptr + row).to(tl.int32) + 1
        base = tl.load(base_ptr + row).to(tl.int64)
        idx_row = table_ptr + base

    e_max = tl.full([N_HEADS], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([N_HEADS], dtype=tl.float32)
    acc0 = tl.zeros([N_HEADS, GROUP], dtype=tl.float32)
    acc1 = tl.zeros([N_HEADS, GROUP], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, loop_end, BLOCK_N):
        cur = start + offs_n
        in_range = cur < loop_end
        raw_page = tl.load(idx_row + cur, mask=in_range, other=-1)
        valid = in_range & (raw_page >= 0)
        page = tl.where(valid, raw_page, 0).to(tl.int64)

        ks0 = tl.load(scales_ptr + page * ss_p + 0, mask=valid, other=0.0)
        ks1 = tl.load(scales_ptr + page * ss_p + 1, mask=valid, other=0.0)
        vs0 = tl.load(scales_ptr + page * ss_p + 2, mask=valid, other=0.0)
        vs1 = tl.load(scales_ptr + page * ss_p + 3, mask=valid, other=0.0)

        k0 = tl.load(cache_k_ptr + page[None, :] * sc_p + offs_g[:, None], mask=valid[None, :], other=0.0).to(tl.bfloat16)
        k1 = tl.load(cache_k_ptr + page[None, :] * sc_p + (GROUP + offs_g)[:, None], mask=valid[None, :], other=0.0).to(tl.bfloat16)
        qk = (tl.dot(q0, k0) * ks0[None, :] + tl.dot(q1, k1) * ks1[None, :]) * sm_scale_log2
        qk = tl.where(valid[None, :], qk, -float("inf"))

        tile_max = tl.max(qk, axis=1)
        n_max = tl.maximum(e_max, tile_max)
        safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.where(valid[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)

        v0 = tl.load(cache_v_ptr + page[:, None] * sc_p + offs_g[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        v1 = tl.load(cache_v_ptr + page[:, None] * sc_p + (GROUP + offs_g)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        p0 = (p * vs0[None, :]).to(tl.bfloat16)
        p1 = (p * vs1[None, :]).to(tl.bfloat16)
        acc0 = acc0 * re_scale[:, None] + tl.dot(p0, v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot(p1, v1)
        e_max = n_max

    inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
    tl.store(out_ptr + row * so_t + offs_h[:, None] * so_h + offs_g[None, :], (acc0 * inv_sum[:, None]).to(tl.bfloat16))
    tl.store(out_ptr + row * so_t + offs_h[:, None] * so_h + (GROUP + offs_g)[None, :], (acc1 * inv_sum[:, None]).to(tl.bfloat16))


@triton.jit
def _mqa_fp8_splitk_kernel(
    q_ptr, cache_k_ptr, cache_v_ptr, scales_ptr,
    indices_ptr, table_ptr, base_ptr, pos_ptr,
    part_out_ptr, part_lse_ptr,
    sq_t, sq_h, sc_p, ss_p, si_t, spo_t, spo_s, spo_h, spl_t, spl_s,
    sm_scale_log2, topk_limit,
    N_HEADS: tl.constexpr, GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr, SPARSE: tl.constexpr,
):
    """Split-K FP8 block-scaled MQA partial reduction across SPLITS parallel blocks per query row."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    offs_h = tl.arange(0, N_HEADS)
    offs_g = tl.arange(0, GROUP)
    q0 = tl.load(q_ptr + row * sq_t + offs_h[:, None] * sq_h + offs_g[None, :]).to(tl.bfloat16)
    q1 = tl.load(q_ptr + row * sq_t + offs_h[:, None] * sq_h + (GROUP + offs_g)[None, :]).to(tl.bfloat16)

    if SPARSE:
        loop_end = topk_limit
        idx_row = indices_ptr + row * si_t
    else:
        loop_end = tl.load(pos_ptr + row).to(tl.int32) + 1
        base = tl.load(base_ptr + row).to(tl.int64)
        idx_row = table_ptr + base

    total_tiles = (loop_end + BLOCK_N - 1) // BLOCK_N
    tiles_per = (total_tiles + SPLITS - 1) // SPLITS
    tile_start = split * tiles_per
    tile_end = tl.minimum(tile_start + tiles_per, total_tiles)

    e_max = tl.full([N_HEADS], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([N_HEADS], dtype=tl.float32)
    acc0 = tl.zeros([N_HEADS, GROUP], dtype=tl.float32)
    acc1 = tl.zeros([N_HEADS, GROUP], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    for t_idx in range(tile_start, tile_end):
        cur = t_idx * BLOCK_N + offs_n
        in_range = cur < loop_end
        raw_page = tl.load(idx_row + cur, mask=in_range, other=-1)
        valid = in_range & (raw_page >= 0)
        page = tl.where(valid, raw_page, 0).to(tl.int64)

        ks0 = tl.load(scales_ptr + page * ss_p + 0, mask=valid, other=0.0)
        ks1 = tl.load(scales_ptr + page * ss_p + 1, mask=valid, other=0.0)
        vs0 = tl.load(scales_ptr + page * ss_p + 2, mask=valid, other=0.0)
        vs1 = tl.load(scales_ptr + page * ss_p + 3, mask=valid, other=0.0)

        k0 = tl.load(cache_k_ptr + page[None, :] * sc_p + offs_g[:, None], mask=valid[None, :], other=0.0).to(tl.bfloat16)
        k1 = tl.load(cache_k_ptr + page[None, :] * sc_p + (GROUP + offs_g)[:, None], mask=valid[None, :], other=0.0).to(tl.bfloat16)
        qk = (tl.dot(q0, k0) * ks0[None, :] + tl.dot(q1, k1) * ks1[None, :]) * sm_scale_log2
        qk = tl.where(valid[None, :], qk, -float("inf"))

        tile_max = tl.max(qk, axis=1)
        n_max = tl.maximum(e_max, tile_max)
        safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.where(valid[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)

        v0 = tl.load(cache_v_ptr + page[:, None] * sc_p + offs_g[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        v1 = tl.load(cache_v_ptr + page[:, None] * sc_p + (GROUP + offs_g)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        p0 = (p * vs0[None, :]).to(tl.bfloat16)
        p1 = (p * vs1[None, :]).to(tl.bfloat16)
        acc0 = acc0 * re_scale[:, None] + tl.dot(p0, v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot(p1, v1)
        e_max = n_max

    inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
    lse = tl.where(e_sum > 0.0, e_max + tl.log2(e_sum), -float("inf"))
    base_po = part_out_ptr + row * spo_t + split * spo_s
    tl.store(base_po + offs_h[:, None] * spo_h + offs_g[None, :], acc0 * inv_sum[:, None])
    tl.store(base_po + offs_h[:, None] * spo_h + (GROUP + offs_g)[None, :], acc1 * inv_sum[:, None])
    tl.store(part_lse_ptr + row * spl_t + split * spl_s + offs_h, lse)


@triton.jit
def _mqa_fp8_combine_kernel(
    part_out_ptr, part_lse_ptr, out_ptr,
    spo_t, spo_s, spo_h, spl_t, spl_s, so_t, so_h,
    N_HEADS: tl.constexpr, GROUP: tl.constexpr, SPLITS: tl.constexpr,
):
    """Exact log2-space online-softmax merge across SPLITS partial attention outputs."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs_s = tl.arange(0, SPLITS)
    offs_g = tl.arange(0, GROUP)
    lses = tl.load(part_lse_ptr + row * spl_t + offs_s * spl_s + head)
    m = tl.max(lses, axis=0)
    safe_m = tl.where(m == -float("inf"), 0.0, m)
    w = tl.where(lses > -float("inf"), tl.exp2(lses - safe_m), 0.0)
    w_sum = tl.sum(w, axis=0)
    inv = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    wn = w * inv

    base_po = part_out_ptr + row * spo_t + offs_s[:, None] * spo_s + head * spo_h
    o0 = tl.sum(tl.load(base_po + offs_g[None, :]) * wn[:, None], axis=0)
    o1 = tl.sum(tl.load(base_po + (GROUP + offs_g)[None, :]) * wn[:, None], axis=0)
    tl.store(out_ptr + row * so_t + head * so_h + offs_g, o0.to(tl.bfloat16))
    tl.store(out_ptr + row * so_t + head * so_h + GROUP + offs_g, o1.to(tl.bfloat16))


class Attention:
    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target):
        self.layer_id = layer_id
        self.num_heads, self.head_dim = target.num_attention_heads, target.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.scale_log2 = (self.head_dim ** -0.5) * _LOG2E
        self.qkv = MxFp8Linear.load(w, [f"{prefix}.wq", f"{prefix}.wk", f"{prefix}.wv"], device)
        self.o = MxFp8Linear.load(w, [f"{prefix}.wo"], device)
        self.indexer = Indexer(w, prefix, layer_id, device, target)

    @property
    def bytes(self) -> int:
        return self.qkv.bytes + self.o.bytes + self.indexer.bytes

    def _cache(self, kv_pool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The packed page rows' FP8 K and V [pages, 256] and their FP32 scales [pages, 4], as views."""
        rows = kv_pool.k[self.layer_id].view(-1, kv_pool.target.kv_row_bytes)
        d = self.head_dim
        return (rows[:, :d].view(torch.float8_e4m3fn), rows[:, d:2 * d].view(torch.float8_e4m3fn),
                rows[:, 2 * d:].view(torch.float32))

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        t = x.shape[0]
        q, k, v = (part.contiguous() for part in self.qkv(x).split([self.q_size, self.head_dim, self.head_dim], dim=-1))
        q = q.view(t, self.num_heads, self.head_dim)
        pages = ctx.out_pages if ctx.mode == "decode" else ctx.pages
        cache_k, cache_v, scales = self._cache(ctx.kv_pool)
        _write_fp8_kv_kernel[(t,)](
            k, v, pages, cache_k, cache_v, scales, k.stride(0), v.stride(0), cache_k.stride(0), scales.stride(0),
            HEAD_DIM=self.head_dim, GROUP=_GROUP, num_warps=2,
        )
        selected = self.indexer.run(x, ctx, pages)
        side, sparse = ctx.extras, selected is not None
        if sparse:  # the dense arguments are unused, and the other way round
            table, base, stride, limit = selected, ctx.positions, selected.stride(0), selected.shape[1]
        else:
            table, base, stride, limit = side.table, side.indptr[side.row_seq], 0, 0
        out = torch.empty((t, self.num_heads, self.head_dim), dtype=torch.bfloat16, device=x.device)
        shared = (q, cache_k, cache_v, scales, table, table, base, ctx.positions)
        strides = (q.stride(0), q.stride(1), cache_k.stride(0), scales.stride(0), stride)
        shape = dict(N_HEADS=self.num_heads, GROUP=_GROUP)
        splits = 8 if t <= 8 else 4 if t <= 32 else 1
        if splits == 1:
            _mqa_fp8_attn_kernel[(t,)](*shared, out, *strides, out.stride(0), out.stride(1), self.scale_log2, limit,
                                       BLOCK_N=64, SPARSE=sparse, num_warps=4, **shape)
            return self.o(out.view(t, self.q_size))
        part = torch.empty((t, splits, self.num_heads, self.head_dim), dtype=torch.float32, device=x.device)
        lse = torch.empty((t, splits, self.num_heads), dtype=torch.float32, device=x.device)
        part_strides = (part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1))
        _mqa_fp8_splitk_kernel[(t, splits)](*shared, part, lse, *strides, *part_strides, self.scale_log2, limit,
                                            BLOCK_N=64, SPLITS=splits, SPARSE=sparse, num_warps=4, **shape)
        _mqa_fp8_combine_kernel[(t, self.num_heads)](part, lse, out, *part_strides, out.stride(0), out.stride(1),
                                                     SPLITS=splits, num_warps=2, **shape)
        return self.o(out.view(t, self.q_size))
