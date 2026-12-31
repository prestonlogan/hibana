"""Sparse MQA NoPE attention and Lightning Indexer for NemoChonk."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hibana.engine.context import ForwardContext
from hibana.kernels import w3
from hibana.kernels.dsa_indexer import INDEX_TOPK, fused_k_norm_scatter, fused_q_quant_scale, layernorm, select_topk
from hibana.kernels.mxfp8 import Mxfp8Linear
from hibana.kernels.sparse_mqa import sparse_mqa_decode_fp8, sparse_mqa_prefill_fp8, write_fp8_kv_cache
from hibana.model.nemochonk.config import INDEXER_NORM_EPS


class NemoChonkIndexer(nn.Module):
    """DSA Lightning Indexer with fused FP8 K scatter and ReLU MQA Top-K selection."""

    def __init__(self, layer_id: int, hidden_size: int, n_heads: int = 4, head_dim: int = 128, topk: int = INDEX_TOPK, eps: float = INDEXER_NORM_EPS):
        super().__init__()
        self.layer_id, self.hidden_size, self.n_heads, self.head_dim, self.topk, self.eps = layer_id, hidden_size, n_heads, head_dim, topk, eps
        self.weights_scale = (head_dim ** -0.5) * (n_heads ** -0.5)
        self.q_input_norm_weight = nn.Parameter(torch.ones((hidden_size,), dtype=torch.bfloat16), requires_grad=False)
        self.q_input_norm_bias = nn.Parameter(torch.zeros((hidden_size,), dtype=torch.bfloat16), requires_grad=False)
        self.wq_b: Mxfp8Linear | None = None
        self.wk_weights_proj = nn.Parameter(torch.empty((head_dim + n_heads, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.k_norm_weight = nn.Parameter(torch.ones((head_dim,), dtype=torch.bfloat16), requires_grad=False)
        self.k_norm_bias = nn.Parameter(torch.zeros((head_dim,), dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor, ctx: ForwardContext, slots: torch.Tensor) -> torch.Tensor | None:
        page_aux, side = ctx.kv_pool.page_aux[f"idx.{self.layer_id}"], ctx.extras
        kw = F.linear(x, self.wk_weights_proj)
        fused_k_norm_scatter(kw[:, :self.head_dim], self.k_norm_weight, self.k_norm_bias, page_aux, slots, eps=self.eps)
        if not side.selecting:
            return None

        q_in = layernorm(x, self.q_input_norm_weight, self.q_input_norm_bias, eps=self.eps)
        q_fp8, w_scaled = fused_q_quant_scale(self.wq_b(q_in).view(x.shape[0], self.n_heads, self.head_dim), kw[:, self.head_dim:], weights_scale=self.weights_scale)
        is_prefill = ctx.mode == "prefill"
        # Sequence-grouped verify streaming wins once >=4 sequences saturate SMs; smaller batches keep warp parallelism.
        verify_steps = (
            ctx.verify_steps
            if (
                ctx.mode == "verify"
                and ctx.verify_rows_seq is None
                and 2 <= ctx.verify_steps <= 8
                and x.shape[0] >= 4 * ctx.verify_steps
                and x.shape[0] % ctx.verify_steps == 0
            )
            else 1
        )
        return select_topk(
            q_fp8, w_scaled, page_aux, side.kv_indices, side.kv_indptr, side.row_seq, ctx.positions,
            topk=self.topk, max_len=side.max_len, output="local" if is_prefill else "pages",
            scores_scratch=None if is_prefill else side.scores_scratch, out=None if is_prefill else side.topk_out,
            verify_steps=verify_steps,
        )


class NemoChonkAttention(nn.Module):
    """Sparse MQA NoPE attention with 528B packed FP8 KV cache."""

    def __init__(self, layer_id: int, hidden_size: int, num_heads: int = 16, num_kv_heads: int = 1, head_dim: int = 256,
                 indexer_n_heads: int = 4, indexer_head_dim: int = 128, index_topk: int = INDEX_TOPK, indexer_eps: float = INDEXER_NORM_EPS):
        super().__init__()
        self.layer_id, self.hidden_size, self.num_heads, self.num_kv_heads, self.head_dim = layer_id, hidden_size, num_heads, num_kv_heads, head_dim
        self.sm_scale = head_dim ** -0.5
        self.wq = self.wk = self.wv = self.wqkv = self.wo = None
        self.indexer = NemoChonkIndexer(layer_id=layer_id, hidden_size=hidden_size, n_heads=indexer_n_heads, head_dim=indexer_head_dim, topk=index_topk, eps=indexer_eps)

    def pack_fused_projections(self) -> Mxfp8Linear | None:
        """Fuse `[wq; wk; wv]` into `wqkv` and rebind `wq, wk, wv` as zero-copy slice views."""
        if self.wq is None or self.wk is None or self.wv is None:
            return None
        if self.wqkv is not None and all(m.weight.untyped_storage().data_ptr() == self.wqkv.weight.untyped_storage().data_ptr() for m in (self.wq, self.wk, self.wv)):
            return self.wqkv
        q_d, k_d, v_d = self.wq.out_features, self.wk.out_features, self.wv.out_features
        fused = self.wqkv = Mxfp8Linear.fuse([self.wq, self.wk, self.wv])
        self.wq, self.wk, self.wv = fused.slice(0, q_d), fused.slice(q_d, q_d + k_d), fused.slice(q_d + k_d, q_d + k_d + v_d)
        return fused

    def uses_w3(self, t: int) -> bool:
        return self.wqkv is not None and self.wqkv.w3 is not None and 1 <= t <= w3.NARROW_ROWS and w3.enabled()

    def can_prequantize_input(self) -> bool:
        if self.wqkv is not None:
            return self.wqkv.weight_scale_swizzled is not None and (self.wqkv.in_features // 32) % 4 == 0
        return all(m is not None and m.weight_scale_swizzled is not None for m in (self.wq, self.wk, self.wv))

    def forward(self, x: torch.Tensor, ctx: ForwardContext, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        t = x.shape[0]
        if t == 0:
            return torch.empty((0, self.hidden_size), dtype=x.dtype, device=x.device)

        q_dim, kv_dim = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        if self.uses_w3(t):
            if prequantized is not None and prequantized[1].dtype == torch.float32:
                qkv = w3.w3_linear(prequantized[0], self.wqkv.w3, x_scale=prequantized[1])
            else:
                qkv = w3.w3_linear(x, self.wqkv.w3)
            q = qkv[:, :q_dim].view(t, self.num_heads, self.head_dim)
            k = qkv[:, q_dim : q_dim + kv_dim].view(t, self.num_kv_heads, self.head_dim)
            v = qkv[:, q_dim + kv_dim :].view(t, self.num_kv_heads, self.head_dim)
        elif self.wqkv is not None:
            pq = prequantized if (prequantized is not None and prequantized[1].dtype == torch.uint8 and self.can_prequantize_input()) else None
            qkv = self.wqkv(x, prequantized=pq)
            q = qkv[:, :q_dim].view(t, self.num_heads, self.head_dim)
            k = qkv[:, q_dim : q_dim + kv_dim].view(t, self.num_kv_heads, self.head_dim)
            v = qkv[:, q_dim + kv_dim :].view(t, self.num_kv_heads, self.head_dim)
        else:
            pq = prequantized if (prequantized is not None and prequantized[1].dtype == torch.uint8 and self.can_prequantize_input()) else None
            q = self.wq(x, prequantized=pq).view(t, self.num_heads, self.head_dim)
            k = self.wk(x, prequantized=pq).view(t, self.num_kv_heads, self.head_dim)
            v = self.wv(x, prequantized=pq).view(t, self.num_kv_heads, self.head_dim)

        slots = ctx.out_pages if ctx.mode == "decode" else ctx.pages
        kv_cache = ctx.kv_pool.k[self.layer_id]
        write_fp8_kv_cache(k.squeeze(1), v.squeeze(1), kv_cache, slots)

        topk_indices, side = self.indexer(x, ctx, slots), ctx.extras
        if ctx.mode == "prefill":
            attn_out = sparse_mqa_prefill_fp8(
                q, kv_cache, topk_indices=topk_indices, topk_kind="local",
                kv_indices=side.kv_indices, kv_indptr=side.kv_indptr, row_seq=side.row_seq,
                positions=ctx.positions, qo_indptr=ctx.cu_seqlens, max_q_len=max(ctx.seq_lens) if ctx.seq_lens else t, sm_scale=self.sm_scale,
            )
        else:
            dense = topk_indices is None
            attn_out = sparse_mqa_decode_fp8(
                q, kv_cache, topk_indices=topk_indices,
                kv_indices=side.kv_indices if dense else None, kv_indptr=side.kv_indptr if dense else None,
                row_seq=side.row_seq if dense else None, positions=ctx.positions if dense else None,
                sm_scale=self.sm_scale, splits=side.splits or None, workspace=side.splitk_workspace,
            )
        return self.wo(attn_out.reshape(t, q_dim))
