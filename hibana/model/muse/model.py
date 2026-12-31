# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer-1.5-30B's text model for the engine: a dense decoder of 52 layers with a norm on each side of every
sublayer, normalized token embeddings and softcapped logits."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.distributed import get_tp_info
from hibana.engine.config import current
from hibana.engine.context import ForwardContext, scratch_prefill_context
from hibana.engine.contracts import ForwardResult
from hibana.kernels.inkling_attention import window_indices
from hibana.kernels.inkling_prefill import softcap
from hibana.kernels.muse import sandwich
from hibana.model.mlp import Mlp
from hibana.model.muse import config as c
from hibana.model.muse.attention import Attention, Layout, PackedRows, PrefillPlans
from hibana.model.muse.linear import PackedLinear, compile_kernels
from hibana.model.rope import PartialRotary
from hibana.target import MUSE, Target
from hibana.weights.modelopt import unpack_fp4
from hibana.weights.safetensors import SnapshotWeights


class PrefillPages:
    """Each prefilling request's pages, its new rows' included, as the model's side inputs."""
    variants = ("dense",)
    packs_rows = True  # a verification needs nothing beside its rows, so sequences of their own lengths pack

    def variant(self, seqs):
        return "dense"

    def for_prefill(self, chunks):
        return [pages for _, _, _, pages in chunks]

    def for_decode(self, reqs, seqs):
        return None

    def for_verify(self, reqs, drafts, seqs):
        return None

    def buffers(self, rows):
        return None

    def fill(self, side, reqs, drafts, seqs, rows, columns=None):
        """Decode and verification need no side buffers."""


class Layer:
    def __init__(self, w, index: int, device: torch.device, cos_sin: torch.Tensor):
        p = f"{c.PREFIX}.layers.{index}"
        # the checkpoint's norm weights are offsets from 1 (the final norm's is the weight itself)
        norm = lambda name: 1.0 + w.get(f"{p}.{name}_layernorm.weight").to(device).float()  # noqa: E731
        self.index = index
        self.input_norm, self.post_attention = norm("input"), norm("post_attention")
        self.pre_mlp, self.post_mlp = norm("pre_feedforward"), norm("post_feedforward")
        self.attn = Attention(w, f"{p}.self_attn", index, device, cos_sin)
        self.mlp = Mlp(w, f"{p}.mlp", device, c.INTERMEDIATE_SIZE)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor, following: torch.Tensor, positions: torch.Tensor, layout: Layout | None,
                kv_pool) -> torch.Tensor:
        """x: the normalized input of this layer; hidden: the stream, updated in place. -> the stream normalized with the
        weight `following`, the next layer's input."""
        x = sandwich(self.attn.forward(x, positions, layout, kv_pool), hidden, self.post_attention, self.pre_mlp, c.POST_NORM_EPS, c.RMS_NORM_EPS)
        return sandwich(self.mlp(x), hidden, self.post_mlp, following, c.POST_NORM_EPS, c.RMS_NORM_EPS)


class Muse:
    def __init__(self, snap: Path, device: torch.device | str = "cuda", log=print, target: Target = MUSE, **_ignored):
        from hibana.cache.ledger import check_load_headroom
        if get_tp_info().size != 1:
            raise ValueError("Muse Glimmer serves on one Spark")
        check_load_headroom(target.weight_load_peak_bytes)
        cfg = current()
        self.device, self.target = torch.device(device), target
        target.load_model_config(snap)
        started = time.perf_counter()
        w = SnapshotWeights(snap)
        self.embed = self._embedding(w)
        self.unit = torch.ones(c.HIDDEN_SIZE, dtype=torch.float32, device=self.device)  # the embedding norm has no weight
        self.rope = PartialRotary(c.HEAD_DIM, c.HEAD_DIM, c.ROPE_THETA, (cfg.max_context or target.context_length) + 32, self.device)
        still = torch.cat([torch.ones(1, c.HEAD_DIM // 2, device=self.device), torch.zeros(1, c.HEAD_DIM // 2, device=self.device)], -1)
        self.layers: list[Layer] = []
        for i in range(c.NUM_LAYERS):
            self.layers.append(Layer(w, i, self.device, self.rope.cos_sin if i in c.LOCAL_LAYERS else still))
            w.close()
            if log and (i + 1) % 13 == 0:
                log(f"  loaded {i + 1}/{c.NUM_LAYERS} layers ({time.perf_counter() - started:.0f}s)")
        self.final_norm = w.get(f"{c.PREFIX}.norm.weight").to(self.device).float()
        self.lm_head = PackedLinear.load(w, ["lm_head"], self.device)
        w.close()
        compile_kernels()
        torch.cuda.synchronize()
        self._extras, self._plans = PrefillPages(), None
        self.stream_bytes = sum(lin.bytes for _, lin in self.linears())
        if log:
            log(f"  weights loaded in {time.perf_counter() - started:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated "
                f"({self.stream_bytes / 1e9:.2f} GB per decode token)")

    def _embedding(self, w) -> torch.Tensor:
        """The NVFP4 embedding as BF16 rows."""
        name = f"{c.PREFIX}.embed_tokens"
        codes, scales, gain = (w.get(f"{name}.{part}").to(self.device) for part in ("weight", "weight_scale", "weight_scale_2"))
        out = torch.empty((c.VOCAB_SIZE, c.HIDDEN_SIZE), dtype=torch.bfloat16, device=self.device)
        for i in range(0, c.VOCAB_SIZE, 16384):
            out[i:i + 16384] = unpack_fp4(codes[i:i + 16384], scales[i:i + 16384]) * gain.float()
        return out

    def linears(self):
        """Every projection a decode token reads (`weights/linear.py`)."""
        for layer in self.layers:
            yield f"layers.{layer.index}.attn.qkvg", layer.attn.qkvg
            yield f"layers.{layer.index}.attn.o", layer.attn.o
            yield f"layers.{layer.index}.mlp.gate_up", layer.mlp.gate_up
            yield f"layers.{layer.index}.mlp.down", layer.mlp.down
        yield "lm_head", self.lm_head

    def forward_extras(self):
        return self._extras

    def register_pages(self, kv_pool) -> None:
        """No per-page rows beyond K/V."""

    def register_state(self, pool) -> None:
        """No per-slot state: a slot marks where a prefix resumes and holds its window's pages."""

    def _layout(self, ctx: ForwardContext) -> Layout | None:
        if ctx.kv_pool is None:
            return None
        if ctx.mode == "prefill":
            if self._plans is None:
                self._plans = PrefillPlans(self.device)
            return self._plans.plan(ctx.kv_pool, ctx.seq_lens if ctx.batched else [ctx.seq_len], ctx.extras)
        decode = ctx.mode == "decode"
        wrapper, pages = (ctx.decode_wrapper, ctx.out_pages) if decode else (ctx.paged_prefill_wrapper, ctx.pages)
        steps = 1 if decode else ctx.verify_steps
        indptr, row_len = wrapper._paged_kv_indptr_buf, (ctx.positions + 1).to(torch.int32)
        sliding = ctx.kv_pool.sliding
        if ctx.verify_rows_seq is not None:
            rows = PackedRows(ctx.cu_seqlens, ctx.verify_rows_seq, ctx.verify_rows_pos, indptr)
            # a sequence's window runs from its first row's first key to its last row's: two rows stand for it
            indices, _ = window_indices(indptr, wrapper._paged_kv_indices_buf, rows.ends, 2, sliding.map, sliding.window,
                                        pages[ctx.cu_seqlens[:-1].repeat_interleave(2)])
            return Layout(wrapper, None, (indptr, indices), pages=pages, window_pages=sliding.map_pages(pages), packed=rows)
        indices, window_pages = window_indices(indptr, wrapper._paged_kv_indices_buf, row_len, steps, sliding.map, sliding.window, pages)
        return Layout(wrapper, None, (indptr, indices), row_len, steps, pages, window_pages)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, ctx: ForwardContext, capture: bool = False) -> ForwardResult:
        if ctx.media_rows is not None:
            raise NotImplementedError("Muse Glimmer serves text only")
        layout = self._layout(ctx)
        hidden = sandwich(None, F.embedding(input_ids, self.embed), None, self.unit, 0.0, c.RMS_NORM_EPS)
        out: dict = {"input_ids": input_ids, "positions": ctx.positions}
        if capture:
            out["embed"], out["layers"] = hidden.clone(), []
        x = sandwich(None, hidden, None, self.layers[0].input_norm, 0.0, c.RMS_NORM_EPS)
        for layer in self.layers:
            last = layer.index + 1 == c.NUM_LAYERS
            if layer.index == ctx.feature_request.queries:
                layer.attn.tap = (out.setdefault("features", {}), ctx.mode == "verify")
            x = layer.forward(x, hidden, self.final_norm if last else self.layers[layer.index + 1].input_norm, ctx.positions, layout, ctx.kv_pool)
            if layer.index in ctx.feature_request.layers:  # a draft reads its tapped layers' outputs
                out.setdefault("features", {})[layer.index] = hidden.clone()
            if capture:
                out["layers"].append((hidden.clone(), None))
        out["norm"] = x
        return out

    def prefill(self, input_ids: torch.Tensor, capture: bool = False) -> dict:
        """Stand-alone prefill without pools (parity tools)."""
        return self.forward(input_ids, scratch_prefill_context(input_ids.shape[0], self.device), capture)

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        # cap tanh(m x / cap) as m times a softcap at cap / m
        return softcap(self.lm_head(hidden), c.VOCAB_SIZE, c.LOGIT_SOFTCAP / c.LOGIT_MULTIPLIER).mul_(c.LOGIT_MULTIPLIER)

    @torch.inference_mode()
    def head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The head's FP32 logits before the multiplier and softcap: what the DFlash2 selector scores."""
        return self.lm_head(hidden)[:, :c.VOCAB_SIZE].float()
