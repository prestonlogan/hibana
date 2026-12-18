"""NemoChonk-Nano built-in sequential MTP drafter (1 DSA + shortcut latent MXFP4 MoE layer, depth 3).

Follows `hibana.model.mtp_layer.MtpLayer` and `NemotronMtpHead` so `proposers/mtp.py` and its CUDA graphs
drive it directly, including `ShortlistHead` (`HIBANA_DRAFT_HEAD=w2`/`w3`) for zero-loss draft head speedup.
"""

from __future__ import annotations

import flashinfer
import torch

from hibana.cache.kv_pool import KvPool
from hibana.kernels import ops
from hibana.model.mtp_layer import MtpLayer
from hibana.model.nemochonk.linear import MxFp8Linear
from hibana.model.nemochonk.moe import NemochonkMoe
from hibana.model.nemotron.norm import RMSNorm


class NemochonkMtpHead(MtpLayer):
    DRAFT_HEADS = True  # supports ShortlistHead (w2/w3 shortlist rescored against exact target lm_head)

    def __init__(self, w, device: torch.device, model, num_pages: int, padding_rows: int = 0):
        t = self.target = getattr(model, "full_target", model.target)
        self.device = device
        self.rope = None
        self.embed = model.embed
        self.lm_head = model.lm_head
        from hibana.proposers.draft_head import TargetHead
        self.draft_head = TargetHead(self.lm_head)
        self.hidden_width = t.hidden_size
        eps = t.rms_norm_eps

        self.enorm = RMSNorm(w.get("mtp_norm_e.weight").to(device), eps)
        self.hnorm = RMSNorm(w.get("mtp_norm_h.weight").to(device), eps)
        self.eh = MxFp8Linear.load(w, ["mtp_linear"], device)

        p = "mtp_layers.0"
        self.attn_norm = RMSNorm(w.get(f"{p}.attention_norm.weight").to(device), eps)
        self.moe_norm = RMSNorm(w.get(f"{p}.ffn_norm.weight").to(device), eps)
        self.final_norm = RMSNorm(w.get("mtp_norm.weight").to(device), eps)

        self.num_heads = t.num_attention_heads  # 16
        self.num_kv_heads = t.num_kv_heads  # 1
        self.head_dim = t.head_dim  # 256
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv = MxFp8Linear.load(w, [f"{p}.attention.wq", f"{p}.attention.wk", f"{p}.attention.wv"], device)
        self.o = MxFp8Linear.load(w, [f"{p}.attention.wo"], device)
        self.moe = NemochonkMoe(w, p, device, t, has_wide_reader=False, use_nf12=False)
        self.shortcut_norm = RMSNorm(self.moe.shortcut_norm, eps)

        from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
        self.ragged = ops.RaggedAttention(device, self.num_heads, self.num_kv_heads, self.head_dim)
        self.kv = KvPool(num_pages, device, layer_ids=[0], dtype=torch.bfloat16, target=t, padding_rows=padding_rows)
        self._ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        self._attn = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self._ws, "NHD")
        self.attention = AttentionPlanner(AttentionGeometry.of_target(t, 1, torch.bfloat16))

    @property
    def bytes(self) -> int:
        return (self.eh.bytes + self.qkv.bytes + self.o.bytes + self.moe.bytes + self.kv.bytes
                + getattr(self.draft_head, "bytes", 0))

    def _qkv_write(self, h: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor):
        t = h.shape[0]
        qkv = self.qkv(h)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        self.kv.write(0, write_pages, k.reshape(t, self.num_kv_heads, self.head_dim), v.reshape(t, self.num_kv_heads, self.head_dim))
        return q.reshape(t, self.num_heads, self.head_dim).contiguous(), qkv

    def _attention(self, h: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor, wrapper) -> torch.Tensor:
        q, _ = self._qkv_write(h, positions, write_pages)
        return self.o(wrapper.run(q, self.kv.cache(0)).view(h.shape[0], self.q_size))

    def _fuse(self, tokens: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        e = self.enorm(torch.nn.functional.embedding(tokens, self.embed))
        return self.eh(torch.cat([e, self.hnorm(hidden)], dim=-1))

    def _attention_input(self, u: torch.Tensor) -> torch.Tensor:
        return self.attn_norm(u)

    def _layer(self, u: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor, wrapper) -> torch.Tensor:
        shortcut_in = self.shortcut_norm(u)
        a = self._attention(self._attention_input(u), positions, write_pages, wrapper)
        x, resid = self.moe_norm.fused_add(a, u)
        routed_out, shared_out = self.moe.forward(x, shortcut_in)
        return self.final_norm(routed_out + shared_out + resid)

    @torch.inference_mode()
    def logits(self, d: torch.Tensor) -> torch.Tensor:
        return self.lm_head(d)

    def head_input(self, d: torch.Tensor) -> torch.Tensor:
        return d

    def set_draft_head(self, ids: torch.Tensor | None = None, fmt: str = "fp8", rescore: int = 0) -> None:
        from hibana.proposers.draft_head import ShortlistHead
        self.draft_head = ShortlistHead(self.lm_head, ids, fmt, rescore)
