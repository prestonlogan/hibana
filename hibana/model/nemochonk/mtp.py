"""NemoChonk-Nano built-in sequential MTP drafter (1 DSA + shortcut latent MXFP4 MoE layer, depth 3).

Follows `hibana.model.mtp_layer.MtpLayer` and `NemotronMtpHead` so `proposers/mtp.py` and its CUDA graphs
drive it directly, including `ShortlistHead` (`HIBANA_DRAFT_HEAD=w2`/`w3`) for zero-loss draft head speedup.
"""

from __future__ import annotations

import os

import flashinfer
import torch

from hibana.cache.kv_pool import KvPool
from hibana.engine.config import current
from hibana.kernels import ops
from hibana.model.mtp_layer import MtpLayer
from hibana.model.nemochonk.linear import MxFp8Linear
from hibana.model.nemochonk.moe import NemochonkMoe
from hibana.model.nemotron.norm import RMSNorm



class _W3DraftLinear:
    """3-bit (w3) decode linear for MTP drafter weights only (100% lossless under exact target verification)."""

    def __init__(self, inner):
        from hibana.proposers.draft_head import pack_rows
        self.inner = inner
        self.out_features = inner.out_features
        self.in_features = inner.in_features
        if hasattr(inner, "dequantize_rows"):
            read = inner.dequantize_rows
        else:
            read = lambda r0, r1: inner.weight[r0:r1].float()
        self.w3 = pack_rows(read, self.out_features, self.in_features, "w3")

    @property
    def bytes(self) -> int:
        return self.w3.bytes + self.inner.bytes

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from hibana.kernels import w3
        flat = x.reshape(-1, x.shape[-1])
        if flat.is_cuda and flat.dtype == torch.bfloat16 and 0 < flat.shape[0] <= w3.MAX_ROWS:
            return w3.w3_linear(flat.contiguous(), self.w3).reshape(*x.shape[:-1], self.out_features)
        return self.inner(x)


class NemochonkMtpHead(MtpLayer):
    DRAFT_HEADS = True  # supports ShortlistHead (w2/w3 shortlist rescored against exact target lm_head)

    def __init__(self, w, device: torch.device, model, num_pages: int, padding_rows: int = 0):
        t = self.target = getattr(model, "full_target", model.target)
        self.device = device
        self.fast_exact = device.type == "cuda" and current().nemochonk_mtp_fast_exact
        self.overlap = torch.cuda.Stream(device) if self.fast_exact else None
        self.rope = None
        self.embed = model.embed
        self.lm_head = model.lm_head
        from hibana.proposers.draft_head import TargetHead
        self.draft_head = TargetHead(self.lm_head)
        self.hidden_width = t.hidden_size
        eps = t.rms_norm_eps

        self.enorm = RMSNorm(w.get("mtp_norm_e.weight").to(device), eps)
        self.hnorm = RMSNorm(w.get("mtp_norm_h.weight").to(device), eps)
        _mtp_w4 = os.environ.get("HIBANA_NEMOCHONK_MTP_W4", "1") == "1" and os.environ.get("HIBANA_NEMOCHONK_MTP_W3", "0") != "1"
        _mtp_eh_w4 = _mtp_w4 and os.environ.get("HIBANA_NEMOCHONK_MTP_EH_W4", "0") == "1"
        self.eh = MxFp8Linear.load(w, ["mtp_linear"], device, fourbit=_mtp_eh_w4)

        p = "mtp_layers.0"
        self.attn_norm = RMSNorm(w.get(f"{p}.attention_norm.weight").to(device), eps)
        self.moe_norm = RMSNorm(w.get(f"{p}.ffn_norm.weight").to(device), eps)
        self.final_norm = RMSNorm(w.get("mtp_norm.weight").to(device), eps)

        self.num_heads = t.num_attention_heads  # 16
        self.num_kv_heads = t.num_kv_heads  # 1
        self.head_dim = t.head_dim  # 256
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv = MxFp8Linear.load(w, [f"{p}.attention.wq", f"{p}.attention.wk", f"{p}.attention.wv"], device, fourbit=_mtp_w4)
        self.o = MxFp8Linear.load(w, [f"{p}.attention.wo"], device, fourbit=_mtp_w4)
        use_nf12 = os.environ.get("HIBANA_NEMOCHONK_NF12", "0") == "1"
        self.moe = NemochonkMoe(w, p, device, t, has_wide_reader=False, use_nf12=use_nf12)
        _mtp_topk = os.environ.get("HIBANA_NEMOCHONK_MTP_TOPK", "")
        if _mtp_topk:
            self.moe.topk = int(_mtp_topk)  # Trial 212: draft-only expert-count knob (env-gated)
        if _mtp_w4 and self.moe.shared.w1.p4 is None and self.moe.shared.w1.qweight is not None:
            from hibana.kernels import q8g32_asym as _q8asym_mod
            self.moe.shared.w1.p4, self.moe.shared.w1.sz4 = _q8asym_mod.pack4(
                self.moe.shared.w1.dequantize().to(torch.bfloat16)
            )
            self.moe.shared.w1.p6 = None
            self.moe.shared.w1.p6_exp = None
        self.shortcut_norm = RMSNorm(self.moe.shortcut_norm, eps)
        if os.environ.get("HIBANA_NEMOCHONK_MTP_W3", "0") == "1":
            self.eh = _W3DraftLinear(self.eh)
            self.qkv = _W3DraftLinear(self.qkv)
            self.o = _W3DraftLinear(self.o)
            self.moe.shared.w1 = _W3DraftLinear(self.moe.shared.w1)
            self.moe.shared.w2 = _W3DraftLinear(self.moe.shared.w2)
            self.moe.down_proj = _W3DraftLinear(self.moe.down_proj)
            self.moe.up_proj = _W3DraftLinear(self.moe.up_proj)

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
        main = routed_out = None
        if self.overlap is not None and 0 < u.shape[0] <= 16:
            main = torch.cuda.current_stream(u.device)
            self.overlap.wait_stream(main)
            with torch.cuda.stream(self.overlap):
                routed_out = self.moe.routed(shortcut_in)
        a = self._attention(self._attention_input(u), positions, write_pages, wrapper)
        x, resid = self.moe_norm.fused_add(a, u)
        if routed_out is None:
            routed_out, shared_out = self.moe.forward(x, shortcut_in)
        else:
            shared_out = self.moe.shared(x)
            main.wait_stream(self.overlap)
            if not torch.cuda.is_current_stream_capturing():
                routed_out.record_stream(main)
        return self.final_norm(routed_out + shared_out + resid)

    @torch.inference_mode()
    def logits(self, d: torch.Tensor) -> torch.Tensor:
        return self.lm_head(d)

    def head_input(self, d: torch.Tensor) -> torch.Tensor:
        return d

    def set_draft_head(self, ids: torch.Tensor | None = None, fmt: str = "fp8", rescore: int = 0) -> None:
        from hibana.proposers.draft_head import ShortlistHead
        self.draft_head = ShortlistHead(self.lm_head, ids, fmt, rescore)
