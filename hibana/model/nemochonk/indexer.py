"""DSA lightning indexer for NemoChonk-Nano: 4 heads x 128 dim, FP8 UE8M0 keys in KvPool page_aux, top-2048 selection."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hibana.kernels import dsa_topk
from hibana.model.nemochonk.linear import Bf16Linear, MxFp8Linear

FAST_SELECT = os.environ.get("HIBANA_NEMOCHONK_FAST_SELECT", "0") == "1"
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
    sk_t, sc_p, eps, amax_floor,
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
    tl.store(cache_s_ptr + page, scale)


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
    sc_p, ss_m,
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
    ks = tl.load(ks_cache_ptr + pages, mask=valid, other=0.0).to(tl.float32)

    score = tl.zeros([BLOCK_K], dtype=tl.float32)
    for h in tl.static_range(N_HEADS):
        qh = tl.load(q_fp8_ptr + row * (N_HEADS * HEAD_DIM) + h * HEAD_DIM + offs_d).to(tl.float32)
        wh = tl.load(w_ptr + row * N_HEADS + h).to(tl.float32)
        dot = tl.sum(k_mat * qh[None, :], axis=1)
        score += wh * tl.maximum(0.0, dot)
    score = tl.where(valid, score * ks, -float("inf"))
    tl.store(scores_ptr + row * ss_m + offs_k, score, mask=offs_k < ss_m)



@triton.jit
def _dsa_score_prefill_fused_kernel(
    q_ptr, w_ptr, k_ptr, ks_ptr, pos_ptr, out_ptr,
    sq_t, sq_h, sw_t, sk_n, so_t,
    T, K_LEN,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
):
    # One program per k block, looping the row blocks inside: the k tile is loaded and
    # transposed once per k block instead of once per (row, k) pair. 4.1x at 32K, bit-identical.
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < K_LEN
    offs_d = tl.arange(0, D)
    k_tile = tl.load(k_ptr + offs_n[:, None] * sk_n + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
    k_t = tl.trans(k_tile)
    ks = tl.load(ks_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    for m0 in range(0, T, BM):
        offs_m = m0 + tl.arange(0, BM)
        mask_m = offs_m < T
        q_pos = tl.load(pos_ptr + offs_m, mask=mask_m, other=-1)
        max_q_pos = tl.max(q_pos, axis=0)
        if pid_n * BN > max_q_pos:
            tl.store(out_ptr + offs_m[:, None] * so_t + offs_n[None, :], float("-inf"), mask=mask_m[:, None] & mask_n[None, :])
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for h in tl.static_range(4):
                q_h = tl.load(q_ptr + offs_m[:, None] * sq_t + h * sq_h + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
                w_h = tl.load(w_ptr + offs_m * sw_t + h, mask=mask_m, other=0.0).to(tl.float32)
                dot = tl.dot(q_h, k_t)
                dot = tl.maximum(dot, 0.0)
                acc += dot * w_h[:, None]
            scores = tl.minimum(acc * ks[None, :], 65504.0)
            causal = offs_n[None, :] > q_pos[:, None]
            scores = tl.where(causal, float("-inf"), scores)
            tl.store(out_ptr + offs_m[:, None] * so_t + offs_n[None, :], scores, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _dsa_score_prefill_fp8_kernel(
    q_ptr, w_ptr, k_ptr, ks_ptr, pos_ptr, out_ptr, sk_n, so_t, T, K_LEN,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
):
    """One program per tile of rows x positions. The FP8 queries and keys go straight to the tensor cores instead of
    being widened to BF16 first: same scores, 1.7x (131K) to 4x (8K) faster."""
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


class NemochonkIndexer:
    """DSA lightning indexer for one attention layer (or MTP layer)."""

    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target, *, use_nf12: bool = False):
        self.layer_id = layer_id
        self.k_name = f"dsa_k.{layer_id}"
        self.ks_name = f"dsa_ks.{layer_id}"
        self.n_heads = target.indexer_n_heads  # 4
        self.head_dim = target.indexer_head_dim  # 128
        self.topk = target.indexer_budget  # 2048
        self.eps = 1e-6
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)

        p = f"{prefix}.indexer"
        self.q_norm_w = w.get(f"{p}.q_input_norm.weight").to(device).contiguous()
        self.q_norm_b = w.get(f"{p}.q_input_norm.bias").to(device).contiguous()
        self.wq_b = MxFp8Linear.load(w, [f"{p}.wq_b"], device)
        self.wk_weights = Bf16Linear.load(w, [f"{p}.wk.weight", f"{p}.weights_proj.weight"], device, use_nf12=use_nf12)
        self.k_norm_w = w.get(f"{p}.k_norm.weight").to(device).contiguous()
        self.k_norm_b = w.get(f"{p}.k_norm.bias").to(device).contiguous()

    @property
    def bytes(self) -> int:
        return self.wq_b.bytes + self.wk_weights.bytes

    def linears(self, prefix: str):
        yield f"{prefix}.indexer.wq_b", self.wq_b
        yield f"{prefix}.indexer.wk_weights", self.wk_weights

    def register(self, kv_pool) -> None:
        kv_pool.register_page_aux(self.k_name, (self.head_dim,), torch.float8_e4m3fn)
        kv_pool.register_page_aux(self.ks_name, (), torch.float32)

    def write_k(self, x: torch.Tensor, kv_pool, token_pages: torch.Tensor) -> torch.Tensor:
        """Compute [k, weights], write normalized FP8 k + UE8M0 scale into kv_pool page_aux, return weights [T, H]."""
        kw = self.wk_weights(x)
        k = kw[:, :self.head_dim].contiguous()
        weights = kw[:, self.head_dim:].contiguous()
        t = k.shape[0]
        if t > 0:
            cache_k = kv_pool.page_aux[self.k_name]
            cache_s = kv_pool.page_aux[self.ks_name]
            _quant_write_k_kernel[(t,)](
                k, self.k_norm_w, self.k_norm_b, token_pages, cache_k, cache_s,
                k.stride(0), cache_k.stride(0), self.eps, _AMAX_FLOOR,
                HEAD_DIM=self.head_dim, num_warps=1,
            )
        return weights

    def select(self, x: torch.Tensor, weights: torch.Tensor, kv_pool, positions: torch.Tensor,
               table: torch.Tensor, base: torch.Tensor, cap: int, chunk: int = 128) -> torch.Tensor:
        """Score all positions [0..pos] in `table` and return selected physical page IDs [T, topk] int32 (-1 padded)."""
        t = x.shape[0]
        if t == 0:
            return torch.empty((0, self.topk), dtype=torch.int32, device=x.device)
        q_in = F.layer_norm(x, (x.shape[-1],), self.q_norm_w, self.q_norm_b, self.eps)
        q = self.wq_b(q_in).view(t, self.n_heads, self.head_dim)
        q_fp8 = torch.empty((t, self.n_heads, self.head_dim), dtype=torch.float8_e4m3fn, device=x.device)
        w_scaled = torch.empty((t, self.n_heads), dtype=torch.float32, device=x.device)
        _quant_q_scale_w_kernel[(t, self.n_heads)](
            q, weights, q_fp8, w_scaled,
            q.stride(0), q.stride(1), weights.stride(0), self.weights_scale, _AMAX_FLOOR,
            N_HEADS=self.n_heads, HEAD_DIM=self.head_dim, num_warps=1,
        )

        cache_k = kv_pool.page_aux[self.k_name]
        cache_s = kv_pool.page_aux[self.ks_name]
        out_pages = torch.full((t, self.topk), -1, dtype=torch.int32, device=x.device)
        k_sel = min(self.topk, cap)
        # Fast tensor-core path for prefill chunks (t >= 32 and single contiguous sequence base)
        use_tc = (t >= 32 and not torch.cuda.is_current_stream_capturing() and bool((base == base[0]).all()))
        if use_tc:
            b0 = int(base[0].item())
            k_len = min(cap, table.numel() - b0)
            seq_pages_i32 = table[b0:b0 + k_len].to(torch.int32)
            seq_pages = seq_pages_i32.long()
            k_sel_eff = min(k_sel, k_len)
            max_pos = int(positions.max().item())
            if max_pos < self.topk:
                cols = torch.arange(k_sel_eff, dtype=torch.int32, device=x.device)
                valid = cols.unsqueeze(0) <= positions.to(torch.int32).unsqueeze(1)
                pages = seq_pages_i32[:k_sel_eff].unsqueeze(0).expand(t, k_sel_eff)
                out_pages[:, :k_sel_eff] = torch.where(valid, pages, torch.full_like(pages, -1))
                return out_pages
            k_fp8 = cache_k.index_select(0, seq_pages).contiguous()
            ks_f = cache_s.index_select(0, seq_pages).contiguous()
            pos_i32 = positions.to(torch.int32).contiguous()
            sub_chunk = 512
            select = dsa_topk.module() if FAST_SELECT else None
            if select is not None and (k_len > select.MAX_POSITIONS or k_sel_eff != self.topk):
                select = None
            sc_buf = torch.empty((min(sub_chunk, t), (k_len + 7) // 8 * 8), dtype=torch.float16, device=x.device)
            for a in range(0, t, sub_chunk):
                b = min(a + sub_chunk, t)
                rows = b - a
                sc = sc_buf[:rows]
                if FAST_SELECT:
                    _dsa_score_prefill_fp8_kernel[(triton.cdiv(k_len, 64), triton.cdiv(rows, 64))](
                        q_fp8[a:b], w_scaled[a:b], k_fp8, ks_f, pos_i32[a:b], sc, k_fp8.stride(0), sc.stride(0),
                        rows, k_len, BM=64, BN=64, D=128, num_warps=4,
                    )
                else:
                    _dsa_score_prefill_fused_kernel[(triton.cdiv(k_len, 64),)](  # Trial 322: BN=64 measured +28 pct on captured call
                        q_fp8[a:b], w_scaled[a:b], k_fp8, ks_f, pos_i32[a:b], sc,
                        q_fp8.stride(0), q_fp8.stride(1), w_scaled.stride(0), k_fp8.stride(0), sc.stride(0),
                        rows, k_len, BM=64, BN=64, D=128, num_warps=8, num_stages=2,
                    )
                if select is not None:
                    select.dsa_topk(sc, pos_i32[a:b], seq_pages_i32, out_pages[a:b])
                    continue
                top_vals, top_pos = sc[:, :k_len].topk(k_sel_eff, dim=-1, sorted=False)
                valid = top_vals > float("-inf")
                pages = seq_pages_i32.index_select(0, top_pos.reshape(-1)).view(rows, k_sel_eff)
                out_pages[a:b, :k_sel_eff] = torch.where(valid, pages, torch.full_like(pages, -1))
            return out_pages

        block_k = 128
        for a in range(0, t, chunk):
            b = min(t, a + chunk)
            rows = b - a
            scores = torch.full((rows, cap), float("-inf"), dtype=torch.float32, device=x.device)
            _dsa_score_kernel[(rows, triton.cdiv(cap, block_k))](
                q_fp8[a:b], w_scaled[a:b], cache_k, cache_s,
                table, base[a:b], positions[a:b], scores,
                cache_k.stride(0), scores.stride(0),
                N_HEADS=self.n_heads, HEAD_DIM=self.head_dim, BLOCK_K=block_k, num_warps=4,
            )
            top_vals, top_pos = scores.topk(k_sel, dim=-1)
            valid = top_vals > float("-inf")
            gather_idx = (base[a:b, None].long() + top_pos.long()).clamp(0, max(table.numel() - 1, 0))
            pages = table[gather_idx]
            out_pages[a:b, :k_sel] = torch.where(valid, pages, torch.full_like(pages, -1))
        return out_pages

    def run(self, x: torch.Tensor, ctx, token_pages: torch.Tensor) -> torch.Tensor | None:
        """Maintain indexer K cache; return selected pages [T, topk] int32 when any row exceeds topk, else None (dense)."""
        weights = self.write_k(x, ctx.kv_pool, token_pages)
        side = ctx.extras
        if side is None:
            return None
        if side.dsa_table is not None:
            if not side.dsa_sparse:
                return None
            base = side.dsa_indptr[side.dsa_row_seq]
            return self.select(x, weights, ctx.kv_pool, ctx.positions, side.dsa_table, base, side.dsa_cap, chunk=x.shape[0])
        if side.dsa_seqs is None:
            return None
        seqs = side.dsa_seqs
        if all(first + n <= self.topk for first, n, _ in seqs):
            return None
        # Eager sparse path (prefill or eager decode/verify past 2048 tokens)
        device = x.device
        cap = max(first + n for first, n, _ in seqs)
        parts, bases = [], []
        offset = 0
        for first, n, pages in seqs:
            p = pages if isinstance(pages, torch.Tensor) else torch.tensor(pages, dtype=torch.int32, device=device)
            parts.append(p.to(device=device, dtype=torch.int32))
            bases.extend([offset] * n)
            offset += p.numel()
        table = torch.cat(parts) if parts else torch.empty(0, dtype=torch.int32, device=device)
        base = torch.tensor(bases, dtype=torch.int32, device=device)
        return self.select(x, weights, ctx.kv_pool, ctx.positions, table, base, cap, chunk=128)
