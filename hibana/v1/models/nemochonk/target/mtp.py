"""The checkpoint's MTP layer, the drafter: one attention and expert layer over its own BF16 pages.

It drafts from the embedding of a token and the target's final norm before it, and its projections run from 4-bit
copies: an error here costs acceptance, never the output."""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F

from hibana.cache.kv_pool import KvPool
from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
from hibana.v1.models.nemochonk.target.linear import MxFp8Linear
from hibana.v1.models.nemochonk.target.moe import Moe
from hibana.v1.models.nemochonk.target.wide_residual import rms_norm


class MtpLayer:
    def __init__(self, w, model, num_pages: int, padding_rows: int):
        t, device = model.target, model.device
        self.target, self.device, self.embed, self.eps = t, device, model.embed, t.rms_norm_eps
        self.heads, self.head_dim, self.width = t.num_attention_heads, t.head_dim, t.hidden_size
        layer = "mtp_layers.0"
        norms = {"token": "mtp_norm_e", "hidden": "mtp_norm_h", "attention": f"{layer}.attention_norm", "ffn": f"{layer}.ffn_norm",
                 "final": "mtp_norm"}
        self.norms = {k: w.get(f"{name}.weight").to(device).contiguous() for k, name in norms.items()}
        self.fuse = MxFp8Linear.load(w, ["mtp_linear"], device)
        self.qkv = MxFp8Linear.load(w, [f"{layer}.attention.w{p}" for p in "qkv"], device)
        self.o = MxFp8Linear.load(w, [f"{layer}.attention.wo"], device)
        self.moe = Moe(w, layer, device, t)
        for projection in (self.qkv, self.o, self.moe.shared.w1):
            projection.add_four_bit()
        # its own K/V, at the target's page numbers; `kv_row_bytes` is the target's packed layout
        self.kv = KvPool(num_pages, device, layer_ids=[0], dtype=torch.bfloat16, target=dataclasses.replace(t, kv_row_bytes=0),
                         padding_rows=padding_rows)
        self.planner = AttentionPlanner(AttentionGeometry(self.heads, 1, self.head_dim))
        import flashinfer

        self._beside = torch.cuda.Stream(device)
        self._attention = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.empty(128 * 2**20, dtype=torch.uint8, device=device), "NHD")

    @property
    def bytes(self) -> int:
        return self.fuse.bytes + self.qkv.bytes + self.o.bytes + self.moe.bytes + self.kv.bytes

    def _norm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.norms[name], self.eps)

    def _input(self, tokens: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self._norm("token", F.embedding(tokens, self.embed)), self._norm("hidden", hidden)], dim=-1))

    def _queries(self, x: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
        """The attention's queries; its keys and values go to `pages`."""
        q, k, v = self.qkv(self._norm("attention", x)).split([self.heads * self.head_dim, self.head_dim, self.head_dim], dim=-1)
        self.kv.write(0, pages, k.reshape(-1, 1, self.head_dim), v.reshape(-1, 1, self.head_dim))
        return q.reshape(-1, self.heads, self.head_dim).contiguous()

    def plan(self, pages: list[torch.Tensor], wrapper=None) -> None:
        """One row a sequence, attending to that sequence's `pages`; `wrapper`: a graph's own."""
        ends = torch.tensor([0, *(p.shape[0] for p in pages)], dtype=torch.int32).cumsum(0).to(torch.int32)  # on the host: planning reads it
        self.planner.paged_prefill(wrapper or self._attention, torch.arange(len(pages) + 1, dtype=torch.int32), ends,
                                   pages[0] if len(pages) == 1 else torch.cat(pages), torch.ones(len(pages), dtype=torch.int32),
                                   causal=True, guard=wrapper is None)

    @torch.inference_mode()
    def write_kv(self, tokens: torch.Tensor, hidden: torch.Tensor, pages: torch.Tensor) -> None:
        self._queries(self._input(tokens, hidden), pages)

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, hidden: torch.Tensor, pages: torch.Tensor, attention=None) -> torch.Tensor:
        """The draft's hidden rows, one a sequence. `attention.run(q, kv)`: a planned wrapper; None: the last `plan`."""
        x = self._input(tokens, hidden)
        main = torch.cuda.current_stream()
        self._beside.wait_stream(main)
        with torch.cuda.stream(self._beside):  # the routed experts read the layer's input, so they run beside the rest
            routed = self.moe.routed(rms_norm(x, self.moe.shortcut_norm, self.eps))
        attended = (attention or self._attention).run(self._queries(x, pages), self.kv.cache(0))
        after = self.o(attended.reshape(-1, self.heads * self.head_dim)) + x
        shared = self.moe.shared(self._norm("ffn", after))
        main.wait_stream(self._beside)
        return self._norm("final", routed + shared + after)
