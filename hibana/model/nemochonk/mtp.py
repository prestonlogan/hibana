"""NemoChonk in-checkpoint MTP layer (`mtp_linear`, single-stream `mtp_layers.0`) as the `mtp` draft head."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from hibana.cache.kv_pool import KvPool
from hibana.engine.config import current
from hibana.engine.upload import upload
from hibana.kernels.dsa_indexer import INDEX_TOPK, fused_k_norm_scatter, fused_q_quant_scale, layernorm, select_topk
from hibana.kernels.mxfp8 import Mxfp8Linear
from hibana.kernels.sparse_mqa import sparse_mqa_decode_bf16, verify_splits, write_bf16_kv_cache
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.nemochonk.attention import NemoChonkIndexer
from hibana.model.nemochonk.config import ACTIVATION_TANH_CLAMP_SCALE, INDEXER_NORM_EPS, exact_arithmetic
from hibana.model.nemochonk.model import _copy_p, _load_attention_tensor, _load_moe_tensor, _pair_mxfp8
from hibana.model.nemochonk.moe import NemoChonkShortcutMoe
from hibana.model.nemochonk.wide_residual import rms_norm
from hibana.proposers.draft_head import TargetHead

PREFIX_MTP = "mtp_"


@dataclass
class _SparseSide:
    kv_indices: torch.Tensor
    kv_indptr: torch.Tensor
    row_seq: torch.Tensor
    positions: torch.Tensor
    max_len: int
    selecting: bool
    scores_scratch: torch.Tensor | None = None
    topk_out: torch.Tensor | None = None
    splits: int | None = None
    splitk_workspace: tuple[torch.Tensor, torch.Tensor] | None = None
    moe_slots: torch.Tensor | None = None


class NemoChonkMtpHead(nn.Module):
    """NemoChonk MTP head with BF16 Sparse MQA, 132 B/tok FP8 indexer `page_aux`, and single-stream Shortcut MoE."""

    DRAFT_HEADS = True
    USES_SPARSE_MQA = True
    BATCH_WRITE_KV = True

    def __init__(self, w, device: torch.device, model, num_pages: int, precision: str | None = None, padding_rows: int = 0):
        super().__init__()
        del precision
        self.device, self.model = torch.device(device), model
        t = self.target = getattr(model, "full_target", model.target)
        self.embed = getattr(model, "embed", getattr(model, "tok_embeddings"))
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            out_w = getattr(model, "output_weight", None)
            if out_w is None:
                raise ValueError("model must provide `lm_head` or `output_weight`")
            lm_head = TrunkLinear(out_w)
        self.lm_head = lm_head
        self.draft_head = TargetHead(self.logits)

        h = self.hidden_size = self.hidden_width = t.hidden_size
        self.eps, self.num_heads, self.num_kv_heads, self.head_dim = t.rms_norm_eps, t.num_attention_heads, t.num_kv_heads, t.head_dim
        self.sm_scale, self.index_topk = self.head_dim ** -0.5, t.indexer_budget or INDEX_TOPK

        for attr in ("norm_e_weight", "norm_h_weight", "mtp_norm_weight", "attention_norm", "ffn_norm"):
            setattr(self, attr, nn.Parameter(torch.ones((h,), dtype=torch.bfloat16, device=self.device), requires_grad=False))
        self.mtp_linear: Mxfp8Linear | None = None
        self.wq = self.wk = self.wv = self.wqkv = self.wkv = self.wo = None
        with torch.device(self.device):
            self.indexer = NemoChonkIndexer(
                layer_id=0, hidden_size=h, n_heads=t.indexer_n_heads, head_dim=t.indexer_head_dim, topk=self.index_topk, eps=INDEXER_NORM_EPS,
            )
            self.moe = NemoChonkShortcutMoe(
                hidden_size=h, num_experts=t.num_experts, topk=t.experts_per_token, moe_intermediate_size=t.moe_intermediate_size,
                latent_size=t.moe_latent_size, routed_scale=t.routed_scaling_factor, clamp_scale=ACTIVATION_TANH_CLAMP_SCALE,
                eps=self.eps, enable_budget=False,
            )
        self.moe.ensure_expert_buffers(self.device)

        bf16_kv_target = dataclasses.replace(t, kv_row_bytes=0)
        self.kv = KvPool(num_pages, self.device, layer_ids=[0], dtype=torch.bfloat16, target=bf16_kv_target, padding_rows=padding_rows)
        self.kv.register_page_aux("idx.0", (t.index_row_bytes,), torch.uint8)
        self._graph_side = None
        if w is not None:
            self._load_weights(w, prefix=getattr(t, "mtp_prefix", PREFIX_MTP))
        self.eval()

    def _load_weights(self, w, prefix: str = PREFIX_MTP) -> None:
        dev = self.device
        pending: dict[str, torch.Tensor] = {}
        items = ((k, v) for k, v in w.items() if k.startswith(prefix)) if isinstance(w, Mapping) else w.iter_tensors([n for n in w.names() if n.startswith(prefix)])
        top_norms = {"mtp_norm_e.weight": "norm_e_weight", "mtp_norm_h.weight": "norm_h_weight", "mtp_norm.weight": "mtp_norm_weight"}

        for name, tensor in items:
            if name in top_norms:
                _copy_p(getattr(self, top_norms[name]), tensor, dev)
            elif name.startswith("mtp_linear."):
                if (lin := _pair_mxfp8(pending, "mtp_linear", name.split(".", 1)[1], tensor, dev)) is not None:
                    self.mtp_linear = lin
            elif name.startswith("mtp_layers.0."):
                self._load_layer_tensor(name[len("mtp_layers.0."):], tensor, pending, dev)
            else:
                raise KeyError(f"unexpected NemoChonk MTP tensor {name!r}")

        if pending:
            if isinstance(w, Mapping) and all(k.endswith(".weight") for k in pending):
                for key, weight in list(pending.items()):
                    self._assign_mxfp8(key[: -len(".weight")], Mxfp8Linear.from_bf16(weight.to(device=dev, dtype=torch.bfloat16)))
                pending.clear()
            else:
                raise ValueError(f"unpaired quantized MTP weights: {sorted(pending)[:8]}")

        self.pack_fused_projections()
        self.moe.swizzle_scales_inplace()
        cfg = current()
        use_w3 = bool(cfg.w3_decode and cfg.w3_checkpoint)
        trunk = "bf16" if (use_w3 and cfg.nemochonk_trunk == "nf12") else cfg.nemochonk_trunk
        self.moe.pack_fused_projections(trunk=trunk)

    def pack_fused_projections(self) -> Mxfp8Linear | None:
        """Fuse `[wq; wk; wv]` into `wqkv` and rebind `wq, wk, wv, wkv` as zero-copy slice views."""
        if self.wq is None or self.wk is None or self.wv is None:
            return None
        q_d, k_d, v_d = self.wq.out_features, self.wk.out_features, self.wv.out_features
        if self.wqkv is not None and all(m.weight.untyped_storage().data_ptr() == self.wqkv.weight.untyped_storage().data_ptr() for m in (self.wq, self.wk, self.wv)):
            if self.wkv is None:
                self.wkv = self.wqkv.slice(q_d, q_d + k_d + v_d)
            return self.wqkv
        fused = self.wqkv = Mxfp8Linear.fuse([self.wq, self.wk, self.wv])
        self.wq, self.wk, self.wv = fused.slice(0, q_d), fused.slice(q_d, q_d + k_d), fused.slice(q_d + k_d, q_d + k_d + v_d)
        self.wkv = fused.slice(q_d, q_d + k_d + v_d)
        return fused

    def _assign_mxfp8(self, key: str, lin: Mxfp8Linear) -> None:
        if key == "mtp_linear":
            self.mtp_linear = lin
        elif key.startswith("mtp_layers.0.attention."):
            attr = key[len("mtp_layers.0.attention."):]
            if attr == "indexer.wq_b":
                self.indexer.wq_b = lin
            else:
                setattr(self, attr, lin)
        elif key.startswith("mtp_layers.0.shared_experts."):
            setattr(self.moe.shared_experts, key[len("mtp_layers.0.shared_experts."):], lin)
        else:
            raise KeyError(f"unexpected MXFP8 MTP key {key!r}")

    def _load_layer_tensor(self, rest: str, tensor: torch.Tensor, pending: dict[str, torch.Tensor], dev: torch.device) -> None:
        if rest in ("attention_norm.weight", "ffn_norm.weight"):
            _copy_p(getattr(self, rest.split(".", 1)[0]), tensor, dev)
        elif rest.startswith("attention."):
            if not _load_attention_tensor(self, rest[len("attention."):], "mtp_layers.0.attention", tensor, pending, dev):
                raise KeyError(f"unexpected MTP attention tensor {rest!r}")
        elif not _load_moe_tensor(self.moe, rest, "mtp_layers.0", tensor, pending, dev):
            raise KeyError(f"unexpected MTP layer tensor {rest!r}")

    def set_draft_head(self, ids: torch.Tensor | None, fmt: str = "fp8", rescore: int = 0) -> None:
        from hibana.proposers.draft_head import ShortlistHead

        self.draft_head = ShortlistHead(self.lm_head, ids, fmt, rescore)

    @property
    def bytes(self) -> int:
        lin_bytes = sum(
            m.bytes for m in (
                self.mtp_linear, self.wq, self.wk, self.wv, self.wo,
                self.indexer.wq_b, self.moe.shared_experts.w1, self.moe.shared_experts.w2,
                self.moe.routed_down_fp8, self.moe.routed_up_fp8,
                self.moe.gate_nf12, self.moe.routed_down_nf12, self.moe.routed_up_nf12,
            ) if m is not None
        )
        param_bytes = sum(
            p.numel() * p.element_size() for p in (
                self.norm_e_weight, self.norm_h_weight, self.mtp_norm_weight, self.attention_norm, self.ffn_norm,
                self.indexer.q_input_norm_weight, self.indexer.q_input_norm_bias, self.indexer.wk_weights_proj,
                self.indexer.k_norm_weight, self.indexer.k_norm_bias, self.moe.shortcut_moe_pre_norm,
                self.moe.gate_weight, self.moe.router_biases, self.moe.routed_expert_down_proj,
                self.moe.routed_expert_norm, self.moe.routed_expert_up_proj, self.moe.w1, self.moe.s1, self.moe.w2, self.moe.s2,
            ) if p is not None
        )
        return lin_bytes + param_bytes + self.kv.bytes + self.draft_head.bytes

    def bind_graph_buffers(self, **kw) -> None:
        """Bind static device buffers for CUDA-graphed `forward_static()`."""
        self._graph_side = _SparseSide(**kw)

    def _build_side(self, qo_lens: list[int], kv_pages: list[torch.Tensor]) -> _SparseSide:
        dev = self.device
        kv_lens = [int(p.shape[0]) for p in kv_pages]
        max_len = max(kv_lens, default=0)
        kv_indices = (
            torch.empty(0, dtype=torch.int32, device=dev) if not kv_pages
            else (kv_pages[0] if len(kv_pages) == 1 else torch.cat(kv_pages)).to(device=dev, dtype=torch.int32).contiguous()
        )
        row_seq_vals = [i for i, q in enumerate(qo_lens) for _ in range(q)]
        pos_vals = [p for q_l, kv_l in zip(qo_lens, kv_lens) for p in range(kv_l - q_l, kv_l)]
        return _SparseSide(
            kv_indices=kv_indices, kv_indptr=upload([0, *accumulate(kv_lens)], torch.int32, dev),
            row_seq=upload(row_seq_vals, torch.int32, dev), positions=upload(pos_vals, torch.int64, dev),
            max_len=max_len, selecting=max_len > self.index_topk,
        )

    def _fuse(self, tokens: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        e = rms_norm(F.embedding(tokens, self.embed), self.norm_e_weight, eps=self.eps)
        h = rms_norm(hidden, self.norm_h_weight, eps=self.eps)
        return self.mtp_linear(torch.cat([e, h], dim=-1))

    def _attention(self, normed_attn: torch.Tensor, write_pages: torch.Tensor, side: _SparseSide) -> torch.Tensor:
        t = normed_attn.shape[0]
        if t == 0:
            return torch.empty_like(normed_attn)
        q_dim, kv_dim = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        if self.wqkv is not None:
            qkv = self.wqkv(normed_attn)
            q = qkv[:, :q_dim].view(t, self.num_heads, self.head_dim)
            k = qkv[:, q_dim : q_dim + kv_dim].view(t, self.num_kv_heads, self.head_dim)
            v = qkv[:, q_dim + kv_dim :].view(t, self.num_kv_heads, self.head_dim)
        else:
            q = self.wq(normed_attn).view(t, self.num_heads, self.head_dim)
            k = self.wk(normed_attn).view(t, self.num_kv_heads, self.head_dim)
            v = self.wv(normed_attn).view(t, self.num_kv_heads, self.head_dim)

        k_pool, v_pool = self.kv.k[0], self.kv.v[0]
        write_bf16_kv_cache(k.squeeze(1), v.squeeze(1), k_pool, v_pool, write_pages)

        idx, page_aux = self.indexer, self.kv.page_aux["idx.0"]
        kw = F.linear(normed_attn, idx.wk_weights_proj)
        fused_k_norm_scatter(kw[:, :idx.head_dim], idx.k_norm_weight, idx.k_norm_bias, page_aux, write_pages, eps=idx.eps)

        topk_indices = None
        if side.selecting:
            q_in = layernorm(normed_attn, idx.q_input_norm_weight, idx.q_input_norm_bias, eps=idx.eps)
            q_fp8, w_scaled = fused_q_quant_scale(idx.wq_b(q_in).view(t, idx.n_heads, idx.head_dim), kw[:, idx.head_dim:], weights_scale=idx.weights_scale)
            topk_indices = select_topk(
                q_fp8, w_scaled, page_aux, side.kv_indices, side.kv_indptr, side.row_seq, side.positions,
                topk=self.index_topk, max_len=side.max_len, output="pages", scores_scratch=side.scores_scratch, out=side.topk_out,
            )

        dense = topk_indices is None
        attn_out = sparse_mqa_decode_bf16(
            q, k_pool, v_pool, topk_indices=topk_indices,
            kv_indices=side.kv_indices if dense else None, kv_indptr=side.kv_indptr if dense else None,
            row_seq=side.row_seq if dense else None, positions=side.positions if dense else None,
            sm_scale=self.sm_scale, splits=side.splits if side.splits is not None else verify_splits(t, occupancy=1), workspace=side.splitk_workspace,
        )
        return self.wo(attn_out.reshape(t, q_dim))

    def _layer(self, u: torch.Tensor, write_pages: torch.Tensor, side: _SparseSide) -> torch.Tensor:
        resid_mid = u + self._attention(rms_norm(u, self.attention_norm, eps=self.eps), write_pages, side)
        normed_ffn = rms_norm(resid_mid, self.ffn_norm, eps=self.eps)
        routed_in = rms_norm(u, self.moe.shortcut_moe_pre_norm, eps=self.eps)
        moe_ctx = SimpleNamespace(mode="decode", slots=side.moe_slots) if side.moe_slots is not None else None
        return rms_norm(resid_mid + self.moe.forward_routed(routed_in, ctx=moe_ctx) + self.moe.forward_shared(normed_ffn), self.mtp_norm_weight, eps=self.eps)

    @torch.inference_mode()
    def write_kv(self, tokens: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor) -> None:
        """Populate both BF16 KV and 132 B/tok FP8 indexer `page_aux` for committed/accepted rows."""
        del positions
        if tokens.shape[0] == 0:
            return
        normed_attn = rms_norm(self._fuse(tokens, hidden), self.attention_norm, eps=self.eps)
        if self.wkv is not None:
            kv = self.wkv(normed_attn)
            k_dim = self.num_kv_heads * self.head_dim
            k = kv[:, :k_dim].view(-1, self.num_kv_heads, self.head_dim)
            v = kv[:, k_dim:].view(-1, self.num_kv_heads, self.head_dim)
        else:
            k = self.wk(normed_attn).view(-1, self.num_kv_heads, self.head_dim)
            v = self.wv(normed_attn).view(-1, self.num_kv_heads, self.head_dim)
        write_bf16_kv_cache(k.squeeze(1), v.squeeze(1), self.kv.k[0], self.kv.v[0], write_pages)
        idx = self.indexer
        k_raw = F.linear(normed_attn, idx.wk_weights_proj[:idx.head_dim])
        fused_k_norm_scatter(k_raw, idx.k_norm_weight, idx.k_norm_bias, self.kv.page_aux["idx.0"], write_pages, eps=idx.eps)

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor, qo_lens: list[int], kv_pages: list[torch.Tensor]) -> torch.Tensor:
        del positions
        return self._layer(self._fuse(tokens, hidden), write_pages, self._build_side(qo_lens, kv_pages))

    @torch.inference_mode()
    def forward_static(self, tokens: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor) -> torch.Tensor:
        del positions
        assert self._graph_side is not None, "bind_graph_buffers() must be called before forward_static()"
        return self._layer(self._fuse(tokens, hidden), write_pages, self._graph_side)

    def head_input(self, d: torch.Tensor) -> torch.Tensor:
        return d

    @torch.inference_mode()
    def logits(self, d: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "head_logits"):
            return self.model.head_logits(d)
        if isinstance(self.lm_head, Mxfp8Linear):
            return self.lm_head(d, out_dtype=torch.float32)
        x = d.to(self.lm_head.weight.dtype) if d.dtype != self.lm_head.weight.dtype else d
        return torch.mm(x, self.lm_head.weight.t(), out_dtype=torch.float32)
