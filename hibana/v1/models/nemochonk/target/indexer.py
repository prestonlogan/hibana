"""The sparse attention's indexer: 4 heads of 128, FP8 keys in the KV pool's page rows, the 2,048 best pages a row."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hibana.v1.models.nemochonk.target.config import INDEXER_NORM_EPS, PAGE_AUX_BYTES
from hibana.v1.models.nemochonk.target.kernels import dsa_topk
from hibana.v1.models.nemochonk.target.linear import Bf16Linear, MxFp8Linear

SELECT_ROWS = 512  # prompt rows scored at once
_AMAX_FLOOR = 1e-10
_FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _ue8m0_quant_vec(vals, amax_floor, fp8_max: tl.constexpr):
    amax = tl.maximum(tl.max(tl.abs(vals), axis=0), amax_floor)
    scale = amax / fp8_max
    scale_bits = (scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    inv_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    q = tl.clamp(vals * inv_scale, -fp8_max, fp8_max).to(tl.float8e4nv)
    return q, scale


@triton.jit
def _quant_write_k_kernel(
    k_ptr, ln_w_ptr, ln_b_ptr, pages_ptr, cache_k_ptr, cache_s_ptr,
    sk_t, sc_p, ss_p, eps, amax_floor,
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    page = tl.load(pages_ptr + tok).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    x = tl.load(k_ptr + tok * sk_t + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / HEAD_DIM
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / HEAD_DIM
    w = tl.load(ln_w_ptr + cols).to(tl.float32)
    b = tl.load(ln_b_ptr + cols).to(tl.float32)
    kn = (xc * tl.math.rsqrt(var + eps) * w + b)
    q, scale = _ue8m0_quant_vec(kn, amax_floor, _FP8_MAX)
    tl.store(cache_k_ptr + page * sc_p + cols, q)
    tl.store(cache_s_ptr + page * ss_p, scale)


@triton.jit
def _quant_q_scale_w_kernel(
    q_ptr, w_ptr, q_fp8_ptr, w_out_ptr,
    sq_t, sq_h, sw_t, weights_scale, amax_floor,
    N_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    vals = tl.load(q_ptr + tok * sq_t + head * sq_h + cols).to(tl.float32)
    q, q_scale = _ue8m0_quant_vec(vals, amax_floor, _FP8_MAX)
    tl.store(q_fp8_ptr + tok * (N_HEADS * HEAD_DIM) + head * HEAD_DIM + cols, q)
    wt = tl.load(w_ptr + tok * sw_t + head).to(tl.float32)
    tl.store(w_out_ptr + tok * N_HEADS + head, wt * q_scale * weights_scale)


@triton.jit
def _dsa_score_kernel(
    q_fp8_ptr, w_ptr, k_cache_ptr, ks_cache_ptr,
    table_ptr, base_ptr, pos_ptr, scores_ptr,
    sc_p, ss_p, ss_m,
    N_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Score one query row against a tile of BLOCK_K candidate positions from page table."""
    row = tl.program_id(0).to(tl.int64)
    k_blk = tl.program_id(1).to(tl.int64)
    base = tl.load(base_ptr + row).to(tl.int64)
    seq_len = tl.load(pos_ptr + row).to(tl.int64) + 1
    offs_k = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    valid = offs_k < seq_len
    pages = tl.where(valid, tl.load(table_ptr + base + offs_k, mask=valid, other=0), 0).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)
    k_mat = tl.load(k_cache_ptr + pages[:, None] * sc_p + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    ks = tl.load(ks_cache_ptr + pages * ss_p, mask=valid, other=0.0).to(tl.float32)

    score = tl.zeros([BLOCK_K], dtype=tl.float32)
    for h in tl.static_range(N_HEADS):
        qh = tl.load(q_fp8_ptr + row * (N_HEADS * HEAD_DIM) + h * HEAD_DIM + offs_d).to(tl.float32)
        wh = tl.load(w_ptr + row * N_HEADS + h).to(tl.float32)
        dot = tl.sum(k_mat * qh[None, :], axis=1)
        score += wh * tl.maximum(0.0, dot)
    score = tl.where(valid, score * ks, -float("inf"))
    tl.store(scores_ptr + row * ss_m + offs_k, score, mask=offs_k < ss_m)


@triton.jit
def _dsa_score_prefill_fp8_kernel(
    q_ptr, w_ptr, k_ptr, ks_ptr, pos_ptr, out_ptr, sk_n, so_t, T, K_LEN,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
):
    """One program per tile of rows x positions; the FP8 queries and keys go straight to the tensor cores."""
    offs_m = tl.program_id(1) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(0) * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < T
    mask_n = offs_n < K_LEN
    q_pos = tl.load(pos_ptr + offs_m, mask=mask_m, other=-1)
    out = out_ptr + offs_m[:, None].to(tl.int64) * so_t + offs_n[None, :]
    if tl.program_id(0) * BN > tl.max(q_pos, axis=0):
        tl.store(out, float("-inf"), mask=mask_m[:, None] & mask_n[None, :])
    else:
        k = tl.load(k_ptr + offs_n[None, :].to(tl.int64) * sk_n + offs_d[:, None], mask=mask_n[None, :], other=0.0)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for h in tl.static_range(4):
            q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * (4 * D) + h * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            w = tl.load(w_ptr + offs_m * 4 + h, mask=mask_m, other=0.0)
            acc += tl.maximum(tl.dot(q, k), 0.0) * w[:, None]
        ks = tl.load(ks_ptr + offs_n, mask=mask_n, other=0.0)
        scores = tl.where(offs_n[None, :] > q_pos[:, None], float("-inf"), tl.minimum(acc * ks[None, :], 65504.0))
        tl.store(out, scores, mask=mask_m[:, None] & mask_n[None, :])


class Indexer:
    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target):
        self.name = f"idx.{layer_id}"
        self.n_heads, self.head_dim = target.indexer_n_heads, target.indexer_head_dim
        self.topk = target.indexer_budget
        self.eps = INDEXER_NORM_EPS
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)
        p = f"{prefix}.indexer"
        self.q_norm_w, self.q_norm_b, self.k_norm_w, self.k_norm_b = (
            w.get(f"{p}.{n}").to(device).contiguous()
            for n in ("q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias"))
        self.wq_b = MxFp8Linear.load(w, [f"{p}.wq_b"], device)
        self.wk_weights = Bf16Linear.load(w, [f"{p}.wk.weight", f"{p}.weights_proj.weight"], device).add_lossless()

    @property
    def bytes(self) -> int:
        return self.wq_b.bytes + self.wk_weights.bytes

    def register(self, kv_pool) -> None:
        kv_pool.register_page_aux(self.name, (PAGE_AUX_BYTES,), torch.uint8)

    def _keys(self, kv_pool) -> tuple[torch.Tensor, torch.Tensor]:
        """The page rows' FP8 key [pages, 128] and its FP32 scale [pages], as views."""
        rows = kv_pool.page_aux[self.name]
        return rows[:, :self.head_dim].view(torch.float8_e4m3fn), rows[:, self.head_dim:].view(torch.float32)[:, 0]

    def write_keys(self, x: torch.Tensor, kv_pool, pages: torch.Tensor) -> torch.Tensor:
        """Write the rows' keys to their pages; returns their head weights [T, H]."""
        kw = self.wk_weights(x)
        k, weights = kw[:, :self.head_dim].contiguous(), kw[:, self.head_dim:].contiguous()
        if x.shape[0]:
            keys, scales = self._keys(kv_pool)
            _quant_write_k_kernel[(k.shape[0],)](
                k, self.k_norm_w, self.k_norm_b, pages, keys, scales,
                k.stride(0), keys.stride(0), scales.stride(0), self.eps, _AMAX_FLOOR, HEAD_DIM=self.head_dim, num_warps=1,
            )
        return weights

    def _queries(self, x: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = x.shape[0]
        q = self.wq_b(F.layer_norm(x, (x.shape[-1],), self.q_norm_w, self.q_norm_b, self.eps)).view(t, self.n_heads, self.head_dim)
        q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        scaled = torch.empty((t, self.n_heads), dtype=torch.float32, device=x.device)
        _quant_q_scale_w_kernel[(t, self.n_heads)](
            q, weights, q_fp8, scaled, q.stride(0), q.stride(1), weights.stride(0), self.weights_scale, _AMAX_FLOOR,
            N_HEADS=self.n_heads, HEAD_DIM=self.head_dim, num_warps=1,
        )
        return q_fp8, scaled

    def run(self, x: torch.Tensor, ctx, pages: torch.Tensor) -> torch.Tensor | None:
        """Write the rows' keys, then each row's selected pages, int32 [T, topk] padded with -1; None while every
        sequence fits the budget and attention reads all of it."""
        weights = self.write_keys(x, ctx.kv_pool, pages)
        side = ctx.extras
        if side is None or not side.sparse or not x.shape[0]:
            return None
        q, scaled = self._queries(x, weights)
        if ctx.mode == "prefill" and side.sequences == 1 and x.shape[0] >= 32:
            return self._select_prompt(q, scaled, ctx.kv_pool, ctx.positions, side)
        return self._select(q, scaled, ctx.kv_pool, ctx.positions, side)

    def _select_prompt(self, q: torch.Tensor, weights: torch.Tensor, kv_pool, positions: torch.Tensor, side) -> torch.Tensor:
        """One sequence's prompt rows, scored on the tensor cores against its keys gathered in order."""
        t, n, table = q.shape[0], side.capacity, side.table
        out = torch.full((t, self.topk), -1, dtype=torch.int32, device=q.device)
        keys, scales = (rows.index_select(0, table.long()).contiguous() for rows in self._keys(kv_pool))
        positions = positions.to(torch.int32).contiguous()
        fused = n <= dsa_topk.module().MAX_POSITIONS
        scratch = torch.empty((min(SELECT_ROWS, t), (n + 7) // 8 * 8), dtype=torch.float16, device=q.device)
        for a in range(0, t, SELECT_ROWS):
            b = min(a + SELECT_ROWS, t)
            scores = scratch[:b - a]
            _dsa_score_prefill_fp8_kernel[(triton.cdiv(n, 64), triton.cdiv(b - a, 64))](
                q[a:b], weights[a:b], keys, scales, positions[a:b], scores, keys.stride(0), scores.stride(0), b - a, n,
                BM=64, BN=64, D=self.head_dim, num_warps=4,
            )
            if fused:
                dsa_topk.module().dsa_topk(scores, positions[a:b], table, out[a:b])
                continue
            best, at = scores[:, :n].topk(self.topk, dim=-1, sorted=False)
            out[a:b] = torch.where(best > float("-inf"), table[at], -1)
        return out

    def _select(self, q: torch.Tensor, weights: torch.Tensor, kv_pool, positions: torch.Tensor, side) -> torch.Tensor:
        """Rows of any sequences against their own page lists: `table` from `base[row]` on."""
        t, n, table = q.shape[0], side.capacity, side.table
        base = side.indptr[side.row_seq]
        out = torch.full((t, self.topk), -1, dtype=torch.int32, device=q.device)
        keys, scales = self._keys(kv_pool)
        k = min(self.topk, n)
        step = t if side.static else 128  # eager batches bound the score matrix
        for a in range(0, t, step):
            b = min(t, a + step)
            scores = torch.full((b - a, n), float("-inf"), dtype=torch.float32, device=q.device)
            _dsa_score_kernel[(b - a, triton.cdiv(n, 128))](
                q[a:b], weights[a:b], keys, scales, table, base[a:b], positions[a:b], scores,
                keys.stride(0), scales.stride(0), scores.stride(0),
                N_HEADS=self.n_heads, HEAD_DIM=self.head_dim, BLOCK_K=128, num_warps=4,
            )
            best, at = scores.topk(k, dim=-1)
            pages = table[(base[a:b, None].long() + at).clamp(max=table.numel() - 1)]
            out[a:b, :k] = torch.where(best > float("-inf"), pages, -1)
        return out
