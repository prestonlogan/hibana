"""Core NemoChonk model (40 hybrid decoder blocks, 3-stream wide residuals, Mistral shard loader)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from hibana import kernels
from hibana.engine.config import current
from hibana.engine.context import ForwardContext
from hibana.engine.contracts import ForwardResult
from hibana.kernels import nf12, w3, w3_moe
from hibana.kernels.dsa_indexer import INDEX_TOPK
from hibana.kernels.mxfp8 import Mxfp8Linear, sm121_enabled, quantize_mxfp8
from hibana.model.gdn_plan import prepare_gdn_prefill
from hibana.model.nemochonk.attention import NemoChonkAttention
from hibana.model.nemochonk.config import (
    ACTIVATION_TANH_CLAMP_SCALE,
    EXPERTS_PER_TOKEN,
    INDEXER_NORM_EPS,
    NUM_RESIDUAL_STREAMS,
    SUBLAYER_BLOCKS,
    WIDE_RESIDUAL_MAX_FORGET,
    check_config,
    exact_arithmetic,
)
from hibana.model.nemochonk.extras import NemoChonkExtras
from hibana.model.nemochonk.gdp import NemoChonkGdp
from hibana.model.nemochonk.moe import NemoChonkDenseFfn, NemoChonkShortcutMoe
from hibana.model.nemochonk.vision import PixtralVision
from hibana.model.nemochonk.wide_residual import WideResidualConnection, WideResidualReadout, wide_write_read_norm
from hibana.target import NEMOCHONK, Target
from hibana.weights import files
from hibana.weights.mistral import MistralWeights


# The sources whose arithmetic writes what the SSD tier stores (K/V, GDP state, the MTP head's K/V): the kernels, and
# the modules that dispatch them
KERNEL_SOURCES = (tuple(Path(kernels.__file__).parent / name for name in (
    "csrc/gdp.cu", "csrc/gdp_conv1d.cu", "csrc/dsa_indexer.cu", "csrc/sparse_mqa.cu", "csrc/mxfp4_moe.cu",
    "csrc/mxfp8_small.cu", "csrc/wide_residual.cu", "csrc/nf12_gemm.cu", "gdp.py", "gdp_prefill.py", "conv1d.py",
    "dsa_indexer.py", "sparse_mqa.py", "mxfp4_moe.py", "mxfp8.py", "wide_residual.py", "nf12.py", "cute/mxfp4_moe_sm121.py"))
    + tuple(Path(__file__).parent / name for name in ("model.py", "gdp.py", "attention.py", "moe.py", "mtp.py", "wide_residual.py")))
W3_SOURCES = tuple(Path(kernels.__file__).parent / name for name in ("csrc/w3_gemm.cu", "w3.py", "w3_moe.py"))


def arithmetic_identity(cfg, experts_per_token: int = EXPERTS_PER_TOKEN) -> dict:
    """What the SSD store keys a NemoChonk server's stored prefixes by beyond the checkpoint: the trunk's format, the
    exact arithmetic, expert sharing and the kernels' sources, so a server never restores another's."""
    # the trunk load_nemochonk packs: nf12's kernels round differently from the bf16 trunk's GEMMs, so they do not share
    identity = {"trunk": "bf16" if (cfg.w3_decode and cfg.w3_checkpoint and cfg.nemochonk_trunk == "nf12") else cfg.nemochonk_trunk,
                "exact": exact_arithmetic(cfg),
                "kernels": hashlib.sha256(b"".join(p.read_bytes() for p in KERNEL_SOURCES)).hexdigest()[:16]}
    if cfg.w3_decode:  # the 3-bit kernels (the checkpoint itself is `w3_identity`)
        identity["w3_kernels"] = hashlib.sha256(b"".join(p.read_bytes() for p in W3_SOURCES)).hexdigest()[:16]
    if 0 < cfg.moe_keep < experts_per_token:  # NemoChonkShortcutMoe.keep: sharing on
        identity["moe_sharing"] = f"{cfg.moe_keep}:{cfg.moe_budget_per_request}:{cfg.moe_budget}"
    return identity


def w3_read_order(target: Target, names, include_lm_head: bool) -> list[str]:
    """The calibrated copies `NemoChonk.attach_calibrated` reads, in its order: block by block the mixer's (GDP: qkvz,
    out; Sparse MQA: wqkv, wo), then the routed experts' (w1, w2, when the checkpoint holds both), then the head's.
    From the layer pattern and the checkpoint's names alone, so the reads can start before the model is built."""
    order = []
    for i in range(target.num_layers):
        mixer = {"linear_attention": ("qkvz", "out"), "full_attention": ("wqkv", "wo")}.get(target.layer_types[i], ())
        order += [f"layers.{i}.mixer.{p}" for p in mixer if f"layers.{i}.mixer.{p}" in names]
        experts = [f"layers.{i}.experts.w1", f"layers.{i}.experts.w2"]
        if target.ffn_layer_types[i] == "moe" and all(e in names for e in experts):
            order += experts
    if include_lm_head and "output" in names:
        order.append("output")
    return order


def _read_ahead_bytes() -> int:
    """HIBANA_W3_READ_AHEAD_GIB in bytes (0: off)."""
    return int(current().w3_read_ahead_gib * 2**30)


def _copy_p(param: torch.Tensor, tensor: torch.Tensor, dev: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    param.data.copy_(tensor.to(device=dev, dtype=dtype))


class NemoChonkDecoderBlock(nn.Module):
    """One of the 40 NemoChonk decoder blocks: GDP or Sparse MQA + optional dense FFN or shortcut MoE."""

    def __init__(self, block_idx: int, layer_type: str, ffn_type: str, target: Target, attn_layer_id: int | None):
        super().__init__()
        self.block_idx, self.layer_type, self.ffn_type = block_idx, layer_type, ffn_type
        self.exact = exact_arithmetic(current())
        h, eps = target.hidden_size, target.rms_norm_eps

        self.attention_connection = WideResidualConnection(NUM_RESIDUAL_STREAMS, WIDE_RESIDUAL_MAX_FORGET)
        self.attention_norm = nn.Parameter(torch.ones((h,), dtype=torch.bfloat16), requires_grad=False)

        if layer_type == "linear_attention":
            self.mixer: NemoChonkGdp | NemoChonkAttention = NemoChonkGdp(
                layer_id=block_idx, hidden_size=h, num_k_heads=target.linear_num_key_heads,
                num_v_heads=target.linear_num_value_heads, head_k_dim=target.linear_key_head_dim,
                head_v_dim=target.linear_value_head_dim, conv_kernel_size=target.linear_conv_kernel,
                num_householder=target.linear_num_householder, eps=eps,
            )
        elif layer_type == "full_attention":
            assert attn_layer_id is not None
            self.mixer = NemoChonkAttention(
                layer_id=attn_layer_id, hidden_size=h, num_heads=target.num_attention_heads,
                num_kv_heads=target.num_kv_heads, head_dim=target.head_dim,
                indexer_n_heads=target.indexer_n_heads, indexer_head_dim=target.indexer_head_dim,
                index_topk=target.indexer_budget or INDEX_TOPK, indexer_eps=INDEXER_NORM_EPS,
            )
        else:
            raise ValueError(f"unsupported layer_type {layer_type!r}")

        self.ffn_connection: WideResidualConnection | None = None
        self.ffn_norm: nn.Parameter | None = None
        self.dense_ffn: NemoChonkDenseFfn | None = None
        self.shortcut_moe: NemoChonkShortcutMoe | None = None

        if ffn_type != "none":
            self.ffn_connection = WideResidualConnection(NUM_RESIDUAL_STREAMS, WIDE_RESIDUAL_MAX_FORGET)
            self.ffn_norm = nn.Parameter(torch.ones((h,), dtype=torch.bfloat16), requires_grad=False)
            if ffn_type == "dense":
                self.dense_ffn = NemoChonkDenseFfn(clamp_scale=ACTIVATION_TANH_CLAMP_SCALE)
            elif ffn_type == "moe":
                self.shortcut_moe = NemoChonkShortcutMoe(
                    hidden_size=h, num_experts=target.num_experts, topk=target.experts_per_token,
                    moe_intermediate_size=target.moe_intermediate_size, latent_size=target.moe_latent_size,
                    routed_scale=target.routed_scaling_factor, clamp_scale=ACTIVATION_TANH_CLAMP_SCALE, eps=eps,
                )
            else:
                raise ValueError(f"unsupported ffn_type {ffn_type!r}")

    def _mixer_can_quantize(self, t: int) -> bool | str:
        if self.mixer.uses_w3(t) and self.attention_norm.is_cuda:
            return "w3"
        if (self.exact and t <= 64) or t <= 16 or self.mixer.uses_w3(t):
            return False
        return self.mixer.can_prequantize_input()

    def _ffn_can_quantize(self, t: int) -> bool:
        if (self.exact and t <= 64) or t <= 16:
            return False
        ffn = self.dense_ffn or (self.shortcut_moe.shared_experts if self.shortcut_moe is not None else None)
        if ffn is None or ffn.uses_w3(t):
            return False
        return ffn.can_prequantize_input()

    def _linear_scales(self, streams: torch.Tensor) -> bool:
        t = streams.shape[0]
        return streams.is_cuda and 1 <= t <= 64 and sm121_enabled(streams.device) and self.attention_norm.numel() >= 128 and (self.attention_norm.numel() & 127) == 0

    def read_entry(self, streams: torch.Tensor, eps: float):
        """Read this block's mixer (and optional shortcut MoE) inputs directly from `streams`."""
        t = streams.shape[0]
        quant1 = self._mixer_can_quantize(t)
        moe = self.shortcut_moe
        kw = (
            dict(
                read_logit2=moe.shortcut_moe_reader.logits, weight2=moe.shortcut_moe_pre_norm,
                eps2=eps, store_normed2=True, quantize2=moe.can_prequantize_routed(t),
            )
            if moe is not None else {}
        )
        _, res1, res2 = wide_write_read_norm(
            streams, self.attention_connection.read_logits, self.attention_norm,
            eps1=eps, store_normed1=True, quantize1=quant1, swizzle_scales=not self._linear_scales(streams), **kw,
        )
        return res1, (res2 if moe is not None else None)

    def _write_and_read_next(
        self, streams: torch.Tensor, conn: WideResidualConnection, update: torch.Tensor,
        extra_update: torch.Tensor | None, next_block: NemoChonkDecoderBlock | None,
        readout: WideResidualReadout, final_norm: nn.Parameter, eps: float, *, capture: bool = False,
    ):
        t = streams.shape[0]
        if next_block is not None:
            moe = next_block.shortcut_moe
            kw = (
                dict(
                    read_logits2=moe.shortcut_moe_reader.logits, weight2=moe.shortcut_moe_pre_norm,
                    eps2=eps, quantize2=moe.can_prequantize_routed(t),
                )
                if moe is not None else {}
            )
            streams, res1, res2 = conn.write_and_read_norm(
                streams, update, next_block.attention_connection.read_logits, next_block.attention_norm,
                eps1=eps, quantize1=next_block._mixer_can_quantize(t), extra_update=extra_update,
                swizzle_scales=not next_block._linear_scales(streams), inplace_write=not capture, **kw,
            )
            return streams, (res1, res2 if moe is not None else None), None

        streams, res1, _ = conn.write_and_read_norm(
            streams, update, readout.logits, final_norm, eps1=eps, quantize1=False,
            extra_update=extra_update, inplace_write=not capture,
        )
        return streams, None, res1[0]

    def forward(
        self, streams: torch.Tensor, block_input: tuple, ctx: ForwardContext,
        next_block: NemoChonkDecoderBlock | None, readout: WideResidualReadout,
        final_norm: nn.Parameter, eps: float, *, capture: bool = False,
    ):
        t = streams.shape[0]
        (mixer_in, mixer_q), moe_res = block_input
        mixer_out = self.mixer(mixer_in, ctx, prequantized=mixer_q)

        if self.ffn_connection is None:
            return self._write_and_read_next(streams, self.attention_connection, mixer_out, None, next_block, readout, final_norm, eps, capture=capture)

        ffn_quant = self._ffn_can_quantize(t)
        streams, (ffn_in, ffn_q), _ = self.attention_connection.write_and_read_norm(
            streams, mixer_out, self.ffn_connection.read_logits, self.ffn_norm,
            eps1=eps, quantize1=ffn_quant, store_normed1=not ffn_quant,
            swizzle_scales=not self._linear_scales(streams), inplace_write=not capture,
        )
        if self.dense_ffn is not None:
            ffn_out, extra = self.dense_ffn(ffn_in, prequantized=ffn_q), None
        else:
            assert self.shortcut_moe is not None and moe_res is not None
            extra = self.shortcut_moe.forward_routed(moe_res[0], ctx, prequantized=moe_res[1])
            ffn_out = self.shortcut_moe.forward_shared(ffn_in, prequantized=ffn_q)
        return self._write_and_read_next(streams, self.ffn_connection, ffn_out, extra, next_block, readout, final_norm, eps, capture=capture)


class NemoChonk(nn.Module):
    """NemoChonk-Nano-95B-A7B-Preview hybrid GDP / Sparse MQA / Shortcut Latent MoE model."""

    LOGITS_CHUNK_ROWS = 1024

    def __init__(self, target: Target = NEMOCHONK, device: torch.device | str = "cuda"):
        super().__init__()
        self.target, self.device = target, torch.device(device)
        self.hidden_size, self.vocab_size, self.norm_eps = target.hidden_size, target.vocab_size, target.rms_norm_eps
        self.num_streams = NUM_RESIDUAL_STREAMS
        self.weights_identity, self._extras, self.vision = "", None, None

        self.lm_head_format = current().nemochonk_lm_head
        self.lm_head: Mxfp8Linear | None = None
        self.lm_head_w3: w3.W3Weight | None = None
        self.output_nf12: nf12.Nf12 | None = None
        self.w3_identity: str | None = None
        self.arithmetic_identity = arithmetic_identity(current(), target.experts_per_token)
        attn_ids = set(target.attention_layer_ids)
        # Allocate parameters directly on `self.device`: building on CPU then `.to(dev)` page-faults ~7.5 GB of
        # untouched empty host pages across GB10 ATS (~36 s wasted before weights overwrite them).
        with torch.device(self.device):
            self.tok_embeddings = nn.Parameter(torch.empty((self.vocab_size, self.hidden_size), dtype=torch.bfloat16), requires_grad=False)
            self.norm = nn.Parameter(torch.ones((self.hidden_size,), dtype=torch.bfloat16), requires_grad=False)
            self.output_weight = nn.Parameter(torch.empty((self.vocab_size, self.hidden_size), dtype=torch.bfloat16), requires_grad=False) if self.lm_head_format == "bf16" else None
            self.wide_residual_readout = WideResidualReadout(self.num_streams)
            self.layers = nn.ModuleList([
                NemoChonkDecoderBlock(i, target.layer_types[i], target.ffn_layer_types[i], target, i if i in attn_ids else None)
                for i in range(target.num_layers)
            ])

    def register_pages(self, kv_pool) -> None:
        """Per-page rows beyond K/V in the executor's KV pool: each attention layer's packed FP8 index key."""
        for lid in kv_pool.layer_ids:
            kv_pool.register_page_aux(f"idx.{lid}", (self.target.index_row_bytes,), torch.uint8)

    def register_state(self, state_pool) -> None:
        return None

    def forward_extras(self, target=None, device=None) -> NemoChonkExtras:
        if self._extras is None:
            self._extras = NemoChonkExtras(self)
        return self._extras

    def linears(self):
        """Yield `(name, Mxfp8Linear)` pairs across attention, indexer, dense FFN, and shared experts."""
        for i, block in enumerate(self.layers):
            if isinstance(block.mixer, NemoChonkAttention):
                for proj in ("wq", "wk", "wv", "wo"):
                    if (lin := getattr(block.mixer, proj, None)) is not None:
                        yield f"layers.{i}.mixer.{proj}", lin
                if block.mixer.indexer.wq_b is not None:
                    yield f"layers.{i}.mixer.indexer.wq_b", block.mixer.indexer.wq_b
            if block.dense_ffn is not None:
                for proj in ("w1", "w2"):
                    if (lin := getattr(block.dense_ffn, proj, None)) is not None:
                        yield f"layers.{i}.ffn.{proj}", lin
            if block.shortcut_moe is not None:
                for proj in ("w1", "w2"):
                    if (lin := getattr(block.shortcut_moe.shared_experts, proj, None)) is not None:
                        yield f"layers.{i}.shared_experts.{proj}", lin
        if self.lm_head is not None:
            yield "output", self.lm_head

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, ctx: ForwardContext, capture: bool = False) -> ForwardResult:
        if ctx.mode == "prefill":
            prepare_gdn_prefill(ctx, len(tokens), tokens.device)

        x = F.embedding(tokens, self.tok_embeddings)
        if ctx.media_rows is not None and ctx.media_embeds is not None:
            x.index_copy_(0, ctx.media_rows, ctx.media_embeds.to(x.dtype))

        streams = x.repeat(1, self.num_streams)
        out: ForwardResult = {"input_ids": tokens, "positions": ctx.positions}
        if capture:
            out["embed"], out["layers"] = x, []
        if not len(self.layers):
            out["norm"] = self.wide_residual_readout.read_normed(streams, self.norm, eps=self.norm_eps)
            return out

        block_input = self.layers[0].read_entry(streams, self.norm_eps)
        normed_out = None
        for i, block in enumerate(self.layers):
            next_block = self.layers[i + 1] if i + 1 < len(self.layers) else None
            streams, block_input, normed_out = block.forward(
                streams, block_input, ctx, next_block, self.wide_residual_readout, self.norm, self.norm_eps, capture=capture,
            )
            if capture:
                out["layers"].append((streams, None))
        out["norm"] = normed_out
        return out

    @torch.inference_mode()
    def head_logits(self, normed: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        """Project normalized `[T, hidden]` rows to `[T, vocab_size]` logits (BF16 on W3 head, FP32 otherwise)."""
        t = normed.shape[0]
        if t == 0:
            if out is not None:
                return out[:0]
            dtype = torch.bfloat16 if (self.lm_head_w3 is not None and w3.enabled()) else torch.float32
            return torch.empty((0, self.vocab_size), dtype=dtype, device=normed.device)
        if self.lm_head_w3 is not None and 1 <= t <= w3.NARROW_ROWS and w3.enabled():
            x = normed.to(torch.bfloat16) if normed.dtype != torch.bfloat16 else normed
            if out is not None and out.dtype == torch.bfloat16:
                return w3.w3_linear(x, self.lm_head_w3, out=out)
            y = w3.w3_linear(x, self.lm_head_w3)
            if out is not None:
                out.copy_(y)
                return out
            return y
        if self.lm_head is not None:
            x = normed.to(torch.bfloat16) if normed.dtype != torch.bfloat16 else normed
            if t <= self.LOGITS_CHUNK_ROWS:
                y = self.lm_head(x, out_dtype=torch.float32)
                if out is not None:
                    out.copy_(y)
                    return out
                return y
            dst = out if out is not None else torch.empty((t, self.vocab_size), dtype=torch.float32, device=x.device)
            for s in range(0, t, self.LOGITS_CHUNK_ROWS):
                e = min(t, s + self.LOGITS_CHUNK_ROWS)
                dst[s:e].copy_(self.lm_head(x[s:e], out_dtype=torch.float32))
            return dst
        if self.output_weight is None:
            raise RuntimeError("NemoChonk output head has not been loaded")
        x = normed.to(self.output_weight.dtype) if normed.dtype != self.output_weight.dtype else normed
        if self.output_nf12 is not None and 1 <= t <= nf12.MAX_ROWS and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
            if out is not None and out.dtype == torch.float32 and out.is_contiguous():
                return nf12.nf12_linear(x, self.output_nf12, out_fp32=True, out=out)
            y = nf12.nf12_linear(x, self.output_nf12, out_fp32=True)
            if out is not None:
                out.copy_(y)
                return out
            return y
        w_t = self.output_weight.t()
        if t <= self.LOGITS_CHUNK_ROWS:
            if out is not None and out.dtype == torch.float32:
                return torch.mm(x, w_t, out_dtype=torch.float32, out=out)
            y = torch.mm(x, w_t, out_dtype=torch.float32)
            if out is not None:
                out.copy_(y)
                return out
            return y
        dst = out if out is not None else torch.empty((t, self.vocab_size), dtype=torch.float32, device=x.device)
        for s in range(0, t, self.LOGITS_CHUNK_ROWS):
            e = min(t, s + self.LOGITS_CHUNK_ROWS)
            if dst.dtype == torch.float32:
                torch.mm(x[s:e], w_t, out_dtype=torch.float32, out=dst[s:e])
            else:
                dst[s:e].copy_(torch.mm(x[s:e], w_t, out_dtype=torch.float32))
        return dst

    def attach_calibrated(self, calibrated, log=print, *, include_lm_head: bool = False) -> str:
        """Attach calibrated 3-bit decode copies (`hibana/weights/nemochonk_w3_import.py`) for <=64-row decode/verify.

        Their files are read and checked on the read pool ahead of their use, in `w3_read_order`, at most
        HIBANA_W3_READ_AHEAD_GIB ahead (`CalibratedWeights.read_ahead`: started here unless the caller started it, as
        `load_nemochonk` does before the trunk); each is still checked against the manifest's SHA-256 before it is
        used. A failure forgets the reads started ahead."""
        cap = _read_ahead_bytes()
        if cap and calibrated.window is None:
            calibrated.read_ahead(w3_read_order(self.target, calibrated.weights, include_lm_head), cap)
        try:
            identity = self._attach_calibrated(calibrated, log, include_lm_head)
        except BaseException:
            files.discard()
            raise
        finally:
            window = calibrated.end_read_ahead()
        if window is not None and log:
            out_of_order = (f"; out of order: {window.skipped} planned files not taken, {window.unplanned} taken unplanned"
                            if window.skipped or window.unplanned else "")
            log(f"  w3: {window.ready} of {window.taken} files read ahead before they were taken "
                f"(peak {window.peak / 2**30:.2f} GiB, cap {window.cap / 2**30:.2f} GiB){out_of_order}")
        return identity

    def _attach_calibrated(self, calibrated, log, include_lm_head: bool) -> str:
        weights = calibrated.weights
        dev = self.device
        attached = 0
        expert_layers = 0
        total_bytes = 0
        expert_bytes = 0

        def _take(name: str, out_f: int, in_f: int):
            nonlocal attached, total_bytes
            if name not in weights:
                return None
            w3w = calibrated.matrix(name, out_f, in_f, dev)
            attached += 1
            total_bytes += w3w.bytes
            return w3w

        for i, blk in enumerate(self.layers):
            if isinstance(blk.mixer, NemoChonkGdp):
                m = blk.mixer
                if (w := _take(f"layers.{i}.mixer.qkvz", m.conv_dim + m.output_dim, m.hidden_size)) is not None:
                    m.qkvz_w3 = w
                    m.qkvz_nf12 = None
                if (w := _take(f"layers.{i}.mixer.out", m.hidden_size, m.output_dim)) is not None:
                    m.out_w3 = w
                    m.out_nf12 = None
            elif isinstance(blk.mixer, NemoChonkAttention):
                m = blk.mixer
                if m.wqkv is not None and (w := _take(f"layers.{i}.mixer.wqkv", m.wqkv.out_features, m.wqkv.in_features)) is not None:
                    m.wqkv.w3 = w
                if m.wo is not None and (w := _take(f"layers.{i}.mixer.wo", m.wo.out_features, m.wo.in_features)) is not None:
                    m.wo.w3 = w
            if blk.shortcut_moe is not None:
                s = blk.shortcut_moe
                if f"layers.{i}.experts.w1" in weights and f"layers.{i}.experts.w2" in weights:
                    fc1 = calibrated.matrix(f"layers.{i}.experts.w1", s.num_experts * s.moe_intermediate_size, s.latent_size, dev)
                    fc2 = calibrated.matrix(f"layers.{i}.experts.w2", s.num_experts * s.latent_size, s.moe_intermediate_size, dev)
                    fc1_luts, fc1_cbs = calibrated.expert_luts(f"layers.{i}.experts.w1", s.num_experts, dev)
                    fc2_luts, fc2_cbs = calibrated.expert_luts(f"layers.{i}.experts.w2", s.num_experts, dev)
                    s.experts_w3 = w3_moe.W3Experts.from_stacked(
                        fc1, fc2, s.num_experts, fc1_luts=fc1_luts, fc1_codebooks=fc1_cbs,
                        fc2_luts=fc2_luts, fc2_codebooks=fc2_cbs,
                    )
                    expert_layers += 1
                    expert_bytes += s.experts_w3.bytes
                    # Release MXFP4 expert buffers if any were allocated
                    for buf in ("w1", "s1", "w2", "s2"):
                        setattr(s, buf, torch.empty(0, dtype=torch.uint8, device=dev))

        if include_lm_head and (w := _take("output", self.vocab_size, self.hidden_size)) is not None:
            self.lm_head_w3 = w
            self.output_nf12 = None

        if dev.type == "cuda":
            torch.cuda.synchronize()
        self.w3_identity = calibrated.identity
        w3._module()
        if log:
            exp_note = f", {expert_layers} MoE layers ({expert_bytes / 2**30:.2f} GiB)" if expert_layers else ""
            lm_eff = "w3" if self.lm_head_w3 is not None else ("fp8" if self.lm_head is not None else "bf16")
            log(
                f"  w3: attached {attached} calibrated matrices ({total_bytes / 2**30:.2f} GiB){exp_note} from {calibrated.directory}"
                f" (lm_head={lm_eff})"
            )
        return calibrated.identity

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project `[T, hidden]` or `[T, 3 * hidden]` wide residual streams to `[T, vocab_size]` logits."""
        normed = self.wide_residual_readout.read_normed(hidden, self.norm, eps=self.norm_eps) if hidden.shape[-1] == self.num_streams * self.hidden_size else hidden
        return self.head_logits(normed)

    @torch.inference_mode()
    def logits_into(self, hidden: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Project `hidden` directly into pre-allocated `out` (`VerifyGraphs._sparse_body`, zero copy)."""
        normed = self.wide_residual_readout.read_normed(hidden, self.norm, eps=self.norm_eps) if hidden.shape[-1] == self.num_streams * self.hidden_size else hidden
        return self.head_logits(normed, out=out)


def _quantize_output_mxfp8(weight: torch.Tensor, device: torch.device) -> Mxfp8Linear:
    n, k = weight.shape
    if k % 32 != 0:
        raise ValueError(f"output.weight in_features={k} must be divisible by 32 for MXFP8")
    if device.type != "cuda":
        raise ValueError("quantized nemochonk_lm_head ('fp8'/'w3') requires a CUDA device")
    qweight = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
    e8m0 = torch.empty((n, k // 32), dtype=torch.uint8, device=device)
    for start in range(0, n, 16384):
        end = min(n, start + 16384)
        part = weight[start:end].to(device=device, dtype=torch.bfloat16).contiguous()
        qp, sp = quantize_mxfp8(part, swizzled=False)
        qweight[start:end].copy_(qp)
        e8m0[start:end].copy_(sp)
        del part, qp, sp
    return Mxfp8Linear(weight=qweight, weight_scale=e8m0)


def _pair_mxfp8(pending: dict[str, torch.Tensor], key: str, part: str, tensor: torch.Tensor, device: torch.device):
    """Stage `weight` or `qscale_weight` until its partner arrives, then quantize on `device`."""
    partner_key = f"{key}.{'qscale_weight' if part == 'weight' else 'weight'}"
    if partner_key not in pending:
        pending[f"{key}.{part}"] = tensor
        return None
    partner = pending.pop(partner_key)
    w, qs = (tensor, partner) if part == "weight" else (partner, tensor)
    lin = Mxfp8Linear.from_bf16(w.to(device=device, dtype=torch.bfloat16), qs.to(device=device))
    del w, qs
    return lin


_INDEXER_SCALARS = ("q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias")
_MOE_SCALARS = {
    "shortcut_moe_reader.read_logit": ("shortcut_moe_reader.logits", torch.float32),
    "shortcut_moe_pre_norm.weight": ("shortcut_moe_pre_norm", torch.bfloat16),
    "gate.weight": ("gate_weight", torch.bfloat16),
    "router_biases": ("router_biases", torch.float32),
    "routed_expert_down_proj.weight": ("routed_expert_down_proj", torch.bfloat16),
    "routed_expert_norm.weight": ("routed_expert_norm", torch.bfloat16),
    "routed_expert_up_proj.weight": ("routed_expert_up_proj", torch.bfloat16),
}


def _resolve_attr(obj, dotted: str):
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _load_attention_tensor(target_obj, attn_rest: str, prefix: str, tensor: torch.Tensor, pending: dict, dev: torch.device) -> bool:
    if attn_rest.startswith(("wq.", "wk.", "wv.", "wo.")):
        proj, part = attn_rest.split(".", 1)
        if (lin := _pair_mxfp8(pending, f"{prefix}.{proj}", part, tensor, dev)) is not None:
            setattr(target_obj, proj, lin)
        return True
    if not attn_rest.startswith("indexer."):
        return False
    idx, irest = target_obj.indexer, attn_rest[len("indexer."):]
    if irest.startswith("wq_b."):
        if (lin := _pair_mxfp8(pending, f"{prefix}.indexer.wq_b", irest.split(".", 1)[1], tensor, dev)) is not None:
            idx.wq_b = lin
    elif irest == "wk.weight":
        _copy_p(idx.wk_weights_proj[:idx.head_dim], tensor, dev)
    elif irest == "weights_proj.weight":
        _copy_p(idx.wk_weights_proj[idx.head_dim:], tensor, dev)
    elif irest in _INDEXER_SCALARS:
        _copy_p(getattr(idx, irest.replace(".", "_")), tensor, dev)
    else:
        return False
    return True


def _load_moe_tensor(moe: NemoChonkShortcutMoe, rest: str, prefix: str, tensor: torch.Tensor, pending: dict, dev: torch.device) -> bool:
    if rest in _MOE_SCALARS:
        attr, dt = _MOE_SCALARS[rest]
        _copy_p(_resolve_attr(moe, attr), tensor, dev, dt)
        return True
    if rest.startswith("shared_experts."):
        proj, part = rest[len("shared_experts."):].split(".", 1)
        if (lin := _pair_mxfp8(pending, f"{prefix}.shared_experts.{proj}", part, tensor, dev)) is not None:
            setattr(moe.shared_experts, proj, lin)
        return True
    if rest.startswith("experts."):
        _, e_str, mat, part = rest.split(".", 3)
        e = int(e_str)
        if mat in ("w1", "w2") and part == "weight":
            getattr(moe, mat)[e].copy_(tensor.to(device=dev, dtype=torch.uint8))
        elif mat in ("w1", "w2") and part == "weight_scale":
            getattr(moe, f"s{mat[1]}")[e].copy_(tensor.view(torch.uint8).to(device=dev))
        else:
            return False
        return True
    return False


_GDP_SLICES = {
    "wq.weight": lambda g, t, d: _copy_p(g.qkv_weight[:g.q_dim], t, d),
    "wk.weight": lambda g, t, d: _copy_p(g.qkv_weight[g.q_dim : g.q_dim + g.k_dim], t, d),
    "wv.weight": lambda g, t, d: _copy_p(g.qkv_weight[g.q_dim + g.k_dim :], t, d),
    "q_conv1d.weight": lambda g, t, d: _copy_p(g.conv_weight[:g.q_dim], t.squeeze(1) if t.ndim == 3 else t, d),
    "k_conv1d.weight": lambda g, t, d: _copy_p(g.conv_weight[g.q_dim : g.q_dim + g.k_dim], t.squeeze(1) if t.ndim == 3 else t, d),
    "v_conv1d.weight": lambda g, t, d: _copy_p(g.conv_weight[g.q_dim + g.k_dim :], t.squeeze(1) if t.ndim == 3 else t, d),
    "w_decay.weight": lambda g, t, d: _copy_p(g.w_decay_beta[:g.num_v_heads], t, d),
    "w_beta.weight": lambda g, t, d: _copy_p(g.w_decay_beta[g.num_v_heads:], t, d),
    "wo_gate.weight": lambda g, t, d: _copy_p(g.z_weight, t, d),
    "decay.A_log": lambda g, t, d: _copy_p(g.A_log, t, d, torch.float32),
    "decay.dt_bias": lambda g, t, d: _copy_p(g.dt_bias, t, d),
    "o_norm.weight": lambda g, t, d: g.set_o_norm_weight(t.to(device=d, dtype=torch.bfloat16)),
    "wo.weight": lambda g, t, d: _copy_p(g.out_weight, t, d),
}
_BLOCK_SCALARS = {
    "attention_norm.weight": ("attention_norm", torch.bfloat16),
    "attention_connection.reader.read_logit": ("attention_connection.read_logits", torch.float32),
    "attention_connection.writer.write_logit": ("attention_connection.write_logits", torch.float32),
    "attention_connection.writer.discount.retention_logit": ("attention_connection.retention_logits", torch.float32),
    "ffn_norm.weight": ("ffn_norm", torch.bfloat16),
    "ffn_connection.reader.read_logit": ("ffn_connection.read_logits", torch.float32),
    "ffn_connection.writer.write_logit": ("ffn_connection.write_logits", torch.float32),
    "ffn_connection.writer.discount.retention_logit": ("ffn_connection.retention_logits", torch.float32),
}
_VISION_MAP = {
    "vision_encoder.patch_conv.weight": "patch_conv",
    "vision_encoder.ln_pre.weight": "ln_pre",
    "pre_mm_projector_norm.weight": "pre_mm_projector_norm",
    "patch_merger.merging_layer.weight": "merging_layer",
    "vision_language_adapter.w_in.weight": "adapter_in",
    "vision_language_adapter.w_out.weight": "adapter_out",
}


def _load_block_tensor(block: NemoChonkDecoderBlock, sub_idx: int, rest: str, tensor: torch.Tensor, pending: dict, dev: torch.device) -> None:
    if rest in _BLOCK_SCALARS:
        attr, dt = _BLOCK_SCALARS[rest]
        _copy_p(_resolve_attr(block, attr), tensor, dev, dt)
    elif rest.startswith("attention."):
        attn_rest = rest[len("attention."):]
        if isinstance(block.mixer, NemoChonkGdp):
            fn = _GDP_SLICES.get(attn_rest)
            if fn is None:
                raise KeyError(f"unexpected GDP tensor {attn_rest!r} at sublayer {sub_idx}")
            fn(block.mixer, tensor, dev)
        elif not _load_attention_tensor(block.mixer, attn_rest, f"layers.{sub_idx}.attention", tensor, pending, dev):
            raise KeyError(f"unexpected attention tensor {attn_rest!r} at sublayer {sub_idx}")
    elif rest.startswith("ffn.ffn."):
        assert block.dense_ffn is not None
        proj, part = rest[len("ffn.ffn."):].split(".", 1)
        if (lin := _pair_mxfp8(pending, f"layers.{sub_idx}.ffn.ffn.{proj}", part, tensor, dev)) is not None:
            setattr(block.dense_ffn, proj, lin)
    elif block.shortcut_moe is not None and _load_moe_tensor(block.shortcut_moe, rest, f"layers.{sub_idx}", tensor, pending, dev):
        return
    else:
        raise KeyError(f"unexpected layer tensor {rest!r} at sublayer {sub_idx} (block {block.block_idx})")


def _load_vision_tensor(vision: PixtralVision, name: str, tensor: torch.Tensor, dev: torch.device) -> None:
    if name in _VISION_MAP:
        _copy_p(getattr(vision, _VISION_MAP[name]), tensor, dev)
    elif name.startswith("vision_encoder.transformer.layers."):
        parts = name.split(".")
        blk, sub = vision.layers[int(parts[3])], ".".join(parts[4:])
        if sub in ("attention_norm.weight", "ffn_norm.weight"):
            _copy_p(getattr(blk, sub.split(".")[0]), tensor, dev)
        elif sub in (
            "attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
            "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight",
        ):
            _copy_p(getattr(blk, sub.split(".")[1]), tensor, dev)
        else:
            raise KeyError(f"unexpected vision layer tensor {name!r}")
    else:
        raise KeyError(f"unexpected vision tensor {name!r}")


def load_nemochonk(snap: Path | str, target: Target = NEMOCHONK, device: torch.device | str = "cuda", **kwargs) -> NemoChonk:
    """Load NemoChonk from a Mistral consolidated checkpoint directory, streaming one shard at a time."""
    try:
        return _load_nemochonk(snap, target, device, **kwargs)
    except BaseException:
        files.discard()  # the 3-bit copies' reads started ahead and not taken
        raise


def _load_nemochonk(snap: Path | str, target: Target, device: torch.device | str, **kwargs) -> NemoChonk:
    cfg = current()
    use_w3 = bool(cfg.w3_decode)
    w3_calibrated = None
    if use_w3:
        hint = (
            "Download it with `hibana fetch nemochonk --w3-only` "
            "(or `python -m hibana.weights.w3_checkpoint fetch --target nemochonk`), "
            "set HIBANA_W3_CHECKPOINT, serve `--exact`, or set `HIBANA_W3_DECODE=0`."
        )
        if not cfg.w3_checkpoint:
            raise ValueError(f"NemoChonk's 3-bit copies are calibrated only: HIBANA_W3_DECODE=1 needs HIBANA_W3_CHECKPOINT. {hint}")
        if not (Path(cfg.w3_checkpoint) / "manifest.json").is_file():
            raise FileNotFoundError(f"NemoChonk 3-bit checkpoint missing manifest.json at {cfg.w3_checkpoint!r}. {hint}")
        from hibana.weights.w3_checkpoint import CalibratedWeights
        w3_calibrated = CalibratedWeights(cfg.w3_checkpoint, revision=target.model_revision)
        if cap := _read_ahead_bytes():  # read and check the 3-bit copies on the read pool while the trunk loads
            w3_calibrated.read_ahead(w3_read_order(target, w3_calibrated.weights, cfg.nemochonk_lm_head == "w3"), cap)

    snap, dev = Path(snap), torch.device(device)
    params = check_config(target, snap)
    model = NemoChonk(target=target, device=dev)
    weights = MistralWeights(snap)
    all_names = weights.names()
    has_vision = bool(cfg.vision) and any(n.startswith("vision_encoder.") for n in all_names)

    if has_vision:
        vc = params.get("vision_encoder") or {}
        with torch.device(dev):
            model.vision = PixtralVision(
                lm_hidden_size=target.hidden_size, hidden_size=vc.get("hidden_size", 2048),
                num_layers=vc.get("num_hidden_layers", 30), num_heads=vc.get("num_attention_heads", 16),
                intermediate_size=vc.get("intermediate_size", 6144), patch_size=vc.get("patch_size", 14),
                spatial_merge_size=vc.get("spatial_merge_size", 2), max_image_size=vc.get("max_image_size", 1540),
                rope_theta=float(vc.get("rope_theta", 10000.0)), eps=target.rms_norm_eps,
            )

    w3_expert_blocks: set[int] = set()
    if use_w3:
        w3_expert_blocks = {
            i for i, blk in enumerate(model.layers)
            if blk.shortcut_moe is not None
            and f"layers.{i}.experts.w1" in w3_calibrated.weights
            and f"layers.{i}.experts.w2" in w3_calibrated.weights
        }

    for i, block in enumerate(model.layers):
        if block.shortcut_moe is not None and i not in w3_expert_blocks:
            block.shortcut_moe.ensure_expert_buffers(dev)

    wanted = [
        n for n in all_names
        if not n.startswith("mtp_")
        and (has_vision or not n.startswith(("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")))
        and not (
            w3_expert_blocks
            and n.startswith("layers.")
            and ".experts." in n
            and SUBLAYER_BLOCKS[int(n.split(".")[1])] in w3_expert_blocks
        )
    ]
    pending: dict[str, torch.Tensor] = {}
    for name, tensor in weights.iter_tensors(wanted):
        if name == "tok_embeddings.weight":
            _copy_p(model.tok_embeddings, tensor, dev)
        elif name == "norm.weight":
            _copy_p(model.norm, tensor, dev)
        elif name == "output.weight":
            if model.lm_head_format in ("fp8", "w3"):
                model.lm_head = _quantize_output_mxfp8(tensor, dev)
            else:
                _copy_p(model.output_weight, tensor, dev)
        elif name == "wide_residual_readout.read_logit":
            _copy_p(model.wide_residual_readout.logits, tensor, dev, torch.float32)
        elif name.startswith("layers."):
            _, s_str, rest = name.split(".", 2)
            sub_idx = int(s_str)
            _load_block_tensor(model.layers[SUBLAYER_BLOCKS[sub_idx]], sub_idx, rest, tensor, pending, dev)
        elif has_vision:
            _load_vision_tensor(model.vision, name, tensor, dev)

    if pending:
        raise ValueError(f"unpaired quantized weights in {snap}: {sorted(pending)[:8]}")

    trunk = "bf16" if (use_w3 and cfg.nemochonk_trunk == "nf12") else cfg.nemochonk_trunk
    if trunk == "nf12" and model.output_weight is not None and model.output_weight.is_cuda and model.hidden_size % nf12.CHUNK == 0:
        model.output_nf12 = nf12.copy(model.output_weight.data)
    for block in model.layers:
        if isinstance(block.mixer, NemoChonkGdp):
            block.mixer.pack_fused_projections(trunk=trunk)
        else:
            block.mixer.pack_fused_projections()
        if block.shortcut_moe is not None:
            block.shortcut_moe.swizzle_scales_inplace()
            block.shortcut_moe.pack_fused_projections(trunk=trunk)

    if use_w3:
        model.attach_calibrated(w3_calibrated, log=kwargs.get("log", print), include_lm_head=cfg.nemochonk_lm_head == "w3")

    model.eval()
    return model
