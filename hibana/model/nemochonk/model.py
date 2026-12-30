"""NemoChonk-Nano-95B-A7B-Preview model for Hibana.

40 decoder blocks (32 GDP linear attention + 8 DSA Sparse MQA), 3-stream wide residual,
4 dense clamped-ReLU^2 FFNs, 28 latent shortcut MXFP4 MoE blocks, Pixtral vision tower,
and built-in 3-token MTP drafter.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.engine.config import current
from hibana.engine.context import ForwardContext, scratch_prefill_context
from hibana.engine.contracts import ForwardResult
from hibana.model.nemochonk.attention import NemochonkAttention
from hibana.model.nemochonk.config import BlockSpec, check_config, parse_block_specs
from hibana.model.nemochonk.extras import NemochonkExtras
from hibana.model.nemochonk.gdp import NemochonkGDP
from hibana.model.nemochonk.linear import Bf16Linear, MxFp8Linear
from hibana.model.nemochonk.moe import ClampedReLU2MLP, NemochonkMoe
from hibana.model.nemochonk.vision import VISION_BYTES, NemochonkVision
from hibana.model.nemochonk.wide_residual import WideResidualConnection, WideResidualReadout
from hibana.weights.safetensors import SnapshotWeights


def _drop_page_cache(snap: Path) -> None:
    """Reclaim hot safetensors page cache on GB10 unified memory after loading."""
    for shard in snap.glob("consolidated-*.safetensors"):
        fd = os.open(shard, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


OVERLAP_ROWS = 16  # writing steps only: prompt batches keep one stream


class DecoderBlock:
    def __init__(self, w: SnapshotWeights, spec: BlockSpec, device: torch.device, target, max_forget: float,
                 *, use_nf12: bool = False):
        self.spec = spec
        self.index = spec.block_idx
        self.eps = target.rms_norm_eps

        ap = f"layers.{spec.attn_sublayer}"
        self.attn_norm_w = w.get(f"{ap}.attention_norm.weight").to(device).contiguous()
        self.attn_conn = WideResidualConnection(
            w.get(f"{ap}.attention_connection.reader.read_logit").to(device),
            w.get(f"{ap}.attention_connection.writer.write_logit").to(device),
            w.get(f"{ap}.attention_connection.writer.discount.retention_logit").to(device),
            max_forget=max_forget,
        )
        if spec.mixer_type == "linear_attention":
            self.mixer = NemochonkGDP(w, f"{ap}.attention", spec.block_idx, device, target, use_nf12=use_nf12)
        else:
            self.mixer = NemochonkAttention(w, f"{ap}.attention", spec.block_idx, device, target, use_nf12=use_nf12)

        self.overlap = None  # a second CUDA stream for the routed experts (HIBANA_NEMOCHONK_OVERLAP)
        self.ffn_norm_w = None
        self.ffn_conn = None
        self.mlp = None
        if spec.ffn_sublayer is not None:
            fp = f"layers.{spec.ffn_sublayer}"
            self.ffn_norm_w = w.get(f"{fp}.ffn_norm.weight").to(device).contiguous()
            self.ffn_conn = WideResidualConnection(
                w.get(f"{fp}.ffn_connection.reader.read_logit").to(device),
                w.get(f"{fp}.ffn_connection.writer.write_logit").to(device),
                w.get(f"{fp}.ffn_connection.writer.discount.retention_logit").to(device),
                max_forget=max_forget,
            )
            if spec.ffn_type == "dense":
                self.mlp = ClampedReLU2MLP(w, f"{fp}.ffn.ffn", device, clamp_scale=16.0)
            else:
                self.mlp = NemochonkMoe(w, fp, device, target, has_wide_reader=True, use_nf12=use_nf12)

    @property
    def bytes(self) -> int:
        return self.mixer.bytes + (self.mlp.bytes if self.mlp is not None else 0)

    def linears(self):
        p = f"layers.{self.index}"
        yield from self.mixer.linears(f"{p}.mixer")
        if self.mlp is not None:
            yield from self.mlp.linears(f"{p}.mlp")

    def input_reads(self):
        """(read1, norm1, read2_or_None, norm2_or_None) for fused cross-block write+read."""
        if isinstance(self.mlp, NemochonkMoe):
            return (self.attn_conn.read_logit, self.attn_norm_w,
                    self.mlp.shortcut_read_logit, self.mlp.shortcut_norm)
        return (self.attn_conn.read_logit, self.attn_norm_w, None, None)

    def forward(self, streams: torch.Tensor, block_in, ctx: ForwardContext, next_reads):
        inplace = not ctx.capture
        if block_in is None:
            r1, n1, r2, n2 = self.input_reads()
            block_in = self.attn_conn.read_normed(streams, n1, self.eps, r2, n2)
        if isinstance(self.mlp, NemochonkMoe):
            attn_in, shortcut_in = block_in
        else:
            attn_in, shortcut_in = block_in, None

        main = routed_out = None
        if self.overlap is not None and shortcut_in is not None and shortcut_in.shape[0] <= OVERLAP_ROWS:
            # The routed experts need only the shortcut, so they run beside the mixer and join at this block's write.
            main = torch.cuda.current_stream()
            self.overlap.wait_stream(main)
            with torch.cuda.stream(self.overlap):
                routed_out = self.mlp.routed(shortcut_in)

        mixer_out = self.mixer.forward(attn_in, ctx)

        if self.mlp is None:
            nr1, nn1, nr2, nn2 = next_reads
            return self.attn_conn.write_and_read(
                streams, mixer_out, nr1, nn1, self.eps,
                next_read2=nr2, next_norm2=nn2, inplace=inplace,
            )

        streams, ffn_in = self.attn_conn.write_and_read(
            streams, mixer_out, self.ffn_conn.read_logit, self.ffn_norm_w, self.eps, inplace=inplace,
        )
        if isinstance(self.mlp, NemochonkMoe):
            if routed_out is not None:
                upd, extra = routed_out, self.mlp.shared(ffn_in)
                main.wait_stream(self.overlap)
            else:
                upd, extra = self.mlp.forward(ffn_in, shortcut_in)
        else:
            upd, extra = self.mlp(ffn_in), None

        nr1, nn1, nr2, nn2 = next_reads
        return self.ffn_conn.write_and_read(
            streams, upd, nr1, nn1, self.eps,
            extra_update=extra, next_read2=nr2, next_norm2=nn2, inplace=inplace,
        )


class Nemochonk:
    def __init__(self, snap: Path, device: torch.device | str = "cuda", log=print, target=None, **_ignored):
        from hibana.cache.ledger import check_load_headroom
        from hibana.target import NEMOCHONK

        target = target or NEMOCHONK
        self.full_target = target
        self.target = target
        self.device = torch.device(device)
        cfg = check_config(target, snap)
        vision_on = current().vision
        use_nf12 = os.environ.get("HIBANA_NEMOCHONK_NF12", "0") == "1"
        check_load_headroom(target.weight_load_peak_bytes + (VISION_BYTES if vision_on else 0))

        self.num_streams = int(cfg["residual"]["wide_residual"]["num_residuals"])  # 3
        self.max_forget = float(cfg["residual"]["wide_residual"]["retention"]["max_forget"])  # 0.1
        self.eos = 2  # </s> in tekken v15

        started = time.perf_counter()
        w = SnapshotWeights(snap)
        self.embed = w.get("tok_embeddings.weight").to(self.device).contiguous()
        lmhead_mxfp8 = os.environ.get("HIBANA_NEMOCHONK_LMHEAD_MXFP8", "0") == "1"
        if lmhead_mxfp8:
            self.lm_head = MxFp8Linear.from_bf16(w.get("output.weight").to(self.device))
        else:
            _stage1_k = int(os.environ.get("HIBANA_HEAD_STAGE1_K", "0") or 0)
            _use_w2_s1 = _stage1_k > 0 and os.environ.get("HIBANA_HEAD_STAGE1_W2", "1") == "1"
            self.lm_head = Bf16Linear.load(w, ["output.weight"], self.device, use_nf12=(use_nf12 and not _use_w2_s1))
            if _use_w2_s1:
                from hibana.proposers.draft_head import pack_rows as _pack_rows
                _w2_k = min(int(os.environ.get("HIBANA_HEAD_STAGE1_W2_K", "2048") or 2048), self.lm_head.in_features)
                self.lm_head.head_stage1_w2 = _pack_rows(
                    lambda r0, r1: self.lm_head.weight[r0:r1, :_w2_k].float(),
                    self.lm_head.out_features, _w2_k, "w2",
                )
                self.lm_head.head_stage1_r = int(os.environ.get("HIBANA_HEAD_STAGE1_R", "256") or 256)
            elif _stage1_k and self.lm_head.nf11 is not None and _stage1_k % 1024 == 0 and _stage1_k < self.lm_head.in_features:
                from hibana.kernels import nf11 as _nf11_mod
                self.lm_head.head_stage1 = _nf11_mod.pack(self.lm_head.weight[:, :_stage1_k].contiguous())
        self.final_readout = WideResidualReadout(w.get("wide_residual_readout.read_logit").to(self.device))
        self.final_norm_w = w.get("norm.weight").to(self.device).contiguous()

        specs = parse_block_specs(cfg)
        self.layers: list[DecoderBlock] = []
        try:
            for spec in specs:
                self.layers.append(DecoderBlock(w, spec, self.device, target, self.max_forget, use_nf12=use_nf12))
                w.close()  # keep unified-memory page-cache pressure flat during load
                if (spec.block_idx + 1) % 8 == 0:
                    _drop_page_cache(snap)
                    if log:
                        log(f"loaded block {spec.block_idx + 1}/{len(specs)} ({time.perf_counter() - started:.1f}s)")
            if self.device.type == "cuda" and os.environ.get("HIBANA_NEMOCHONK_OVERLAP", "0") == "1":
                overlap = torch.cuda.Stream(self.device)
                for blk in self.layers:
                    blk.overlap = overlap
            self.vision = NemochonkVision(w, cfg, self.embed, self.device) if vision_on else None
        finally:
            w.close()

        _drop_page_cache(snap)
        if self.device.type == "cuda":
            if use_nf12:
                _ = self.lm_head(torch.zeros((5, self.lm_head.in_features), dtype=torch.bfloat16, device=self.device))
            seen_mxfp8 = set()
            for blk in self.layers:
                for _, lin in blk.linears():
                    if isinstance(lin, MxFp8Linear):
                        key = (lin.in_features, lin.out_features)
                        if key not in seen_mxfp8:
                            seen_mxfp8.add(key)
                            for wm in (512, 2048, 4096):
                                _ = lin(torch.zeros((wm, lin.in_features), dtype=torch.bfloat16, device=self.device))
            for blk in self.layers:
                if isinstance(blk.mlp, NemochonkMoe):
                    for wm in (64, 257, 3584):
                        _w_x = torch.zeros((wm, blk.mlp.experts.latent), dtype=torch.bfloat16, device=self.device)
                        _w_id = torch.zeros((wm, blk.mlp.topk), dtype=torch.int32, device=self.device)
                        _w_wt = torch.zeros((wm, blk.mlp.topk), dtype=torch.float32, device=self.device)
                        _ = blk.mlp.experts._prefill_grouped(_w_x, _w_id, _w_wt)
                        del _w_x, _w_id, _w_wt
                    break
            for blk in self.layers:
                if hasattr(blk.mixer, "wqkv_gate_db"):
                    _ = blk.mixer.wqkv_gate_db(torch.zeros((3584, 3072), dtype=torch.bfloat16, device=self.device))
                    _ = blk.mixer.wo(torch.zeros((3584, 1536), dtype=torch.bfloat16, device=self.device))
                    break
            # Warm causal_conv1d_fn prefill path + gated_rms_norm_after_gate
            from hibana.kernels.conv1d import causal_conv1d_fn
            from hibana.model.nemochonk.gdp import gated_rms_norm_after_gate
            for blk in self.layers:
                if hasattr(blk.mixer, "conv_weight"):
                    _cs = torch.zeros((1, blk.mixer.conv_dim, 3), dtype=torch.bfloat16, device=self.device)
                    _ci = torch.tensor([0], dtype=torch.int32, device=self.device)
                    for _tc in (64, 3584):
                        _cm = torch.zeros((blk.mixer.conv_dim, _tc), dtype=torch.bfloat16, device=self.device)
                        _cu = torch.tensor([0, _tc], dtype=torch.int32, device=self.device)
                        _ = causal_conv1d_fn(_cm, blk.mixer.conv_weight, activation="silu", conv_states=_cs, has_initial_state=torch.tensor([False], device=self.device), cache_indices=_ci, query_start_loc=_cu, seq_lens_cpu=[_tc])
                        del _cm, _cu
                    _cm = _cu = None
                    _ = gated_rms_norm_after_gate(torch.zeros((64, 24, 64), dtype=torch.bfloat16, device=self.device).reshape(-1, 64), torch.zeros((64 * 24, 64), dtype=torch.bfloat16, device=self.device), blk.mixer.o_norm_w[:64], 1e-5, 64)
                    del _cm, _cs, _ci, _cu
                    break
            from hibana.kernels.fla.chunk import chunk_gated_delta_rule
            from hibana.kernels.fla.index import prepare_chunk_indices, prepare_chunk_offsets
            _st = torch.zeros((1, 24, 64, 128), dtype=torch.float32, device=self.device)
            _si = torch.tensor([0], dtype=torch.int32, device=self.device)
            for _tw in (192, 10560):  # 192 (short) + 10560 = 3*3520 (4K/32K NT_BUCKET!)
                _eq = torch.zeros((1, _tw, 24, 128), dtype=torch.bfloat16, device=self.device)
                _ev = torch.zeros((1, _tw, 24, 64), dtype=torch.bfloat16, device=self.device)
                _eg = torch.zeros((1, _tw, 24), dtype=torch.float32, device=self.device)
                _cu = torch.tensor([0, _tw], dtype=torch.int32, device=self.device)
                _ci = prepare_chunk_indices(_cu, 64)
                _co = prepare_chunk_offsets(_cu, 64)
                _ = chunk_gated_delta_rule(q=_eq, k=_eq, v=_ev, g=_eg, beta=_eg, initial_state=_st, initial_state_indices=_si,
                                           cu_seqlens=_cu, chunk_indices=_ci, chunk_offsets=_co, use_qk_l2norm_in_kernel=True)
                del _eq, _ev, _eg, _cu, _ci, _co
            del _st, _si
            from hibana.model.nemochonk.attention import _mqa_fp8_attn_kernel, _write_fp8_kv_kernel, _HEAD_DIM, _GROUP
            from hibana.model.nemochonk.indexer import _quant_write_k_kernel, _quant_q_scale_w_kernel, _dsa_score_prefill_fused_kernel, _AMAX_FLOOR
            _t = 64
            _q = torch.zeros((_t, 16, _HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            _kv = torch.zeros((_t, _HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            _ck = torch.zeros((_t, _HEAD_DIM), dtype=torch.float8_e4m3fn, device=self.device)
            _sc = torch.ones((_t, 4), dtype=torch.float32, device=self.device)
            _pg = torch.arange(_t, dtype=torch.int32, device=self.device)
            _bs = torch.zeros((_t,), dtype=torch.int32, device=self.device)
            _sel = _pg.unsqueeze(0).expand(_t, _t).contiguous()
            _out = torch.empty_like(_q)
            _write_fp8_kv_kernel[(_t,)](_kv, _kv, _pg, _ck, _ck, _sc, _kv.stride(0), _kv.stride(0), _ck.stride(0), _sc.stride(0), HEAD_DIM=_HEAD_DIM, GROUP=_GROUP, num_warps=2)
            _mqa_fp8_attn_kernel[(_t,)](_q, _ck, _ck, _sc, _pg, _pg, _bs, _pg, _out, _q.stride(0), _q.stride(1), _ck.stride(0), _sc.stride(0), 0, _out.stride(0), _out.stride(1), 0.09, 0, N_HEADS=16, GROUP=_GROUP, BLOCK_N=64, SPARSE=False, num_warps=4)
            _mqa_fp8_attn_kernel[(_t,)](_q, _ck, _ck, _sc, _sel, _sel, _pg, _pg, _out, _q.stride(0), _q.stride(1), _ck.stride(0), _sc.stride(0), _sel.stride(0), _out.stride(0), _out.stride(1), 0.09, _t, N_HEADS=16, GROUP=_GROUP, BLOCK_N=64, SPARSE=True, num_warps=4)
            _ik = torch.zeros((_t, 128), dtype=torch.bfloat16, device=self.device)
            _iw = torch.ones((128,), dtype=torch.bfloat16, device=self.device)
            _ick = torch.zeros((_t, 128), dtype=torch.float8_e4m3fn, device=self.device)
            _ics = torch.ones((_t,), dtype=torch.float32, device=self.device)
            _quant_write_k_kernel[(_t,)](_ik, _iw, _iw, _pg, _ick, _ics, _ik.stride(0), _ick.stride(0), 1e-6, _AMAX_FLOOR, HEAD_DIM=128, num_warps=1)
            _iq = torch.zeros((_t, 4, 128), dtype=torch.bfloat16, device=self.device)
            _iwt = torch.ones((_t, 4), dtype=torch.bfloat16, device=self.device)
            _iq8 = torch.zeros((_t, 4, 128), dtype=torch.float8_e4m3fn, device=self.device)
            _iwo = torch.zeros((_t, 4), dtype=torch.float32, device=self.device)
            _quant_q_scale_w_kernel[(_t, 4)](_iq, _iwt, _iq8, _iwo, _iq.stride(0), _iq.stride(1), _iwt.stride(0), 0.044, _AMAX_FLOOR, N_HEADS=4, HEAD_DIM=128, num_warps=1)
            _ds_sc = torch.empty((64, 128), dtype=torch.float16, device=self.device)
            _dsa_score_prefill_fused_kernel[(1, 1)](_iq8, _iwo, _ick, _ics, _pg, _ds_sc, _iq8.stride(0), _iq8.stride(1), _iwo.stride(0), _ick.stride(0), _ds_sc.stride(0), 64, 64, BM=64, BN=64, D=128, num_warps=4, num_stages=2)
            del _ds_sc, _q, _kv, _ck, _sc, _pg, _bs, _sel, _out, _ik, _iw, _ick, _ics, _iq, _iwt, _iq8, _iwo
            try:
                from hibana.kernels import nemochonk_ops as _no
                _no.minp_verify(
                    torch.zeros((1, 4, 256), dtype=torch.bfloat16, device=self.device),
                    torch.full((4,), -5.0, dtype=torch.float32, device=self.device),
                    torch.zeros((1, 3), dtype=torch.int64, device=self.device),
                    None, None,
                    torch.full((1, 4), 0.5, dtype=torch.float32, device=self.device),
                    torch.ones((1,), dtype=torch.float32, device=self.device),
                )
            except Exception:
                pass
            torch.cuda.synchronize()
        if log:
            log(f"NemoChonk-Nano loaded in {time.perf_counter() - started:.1f}s ({self.bytes / 2**30:.2f} GiB weights)")

    @property
    def bytes(self) -> int:
        return (self.embed.numel() * 2 + self.lm_head.bytes
                + sum(blk.bytes for blk in self.layers)
                + (VISION_BYTES if self.vision is not None else 0))

    def linears(self):
        for blk in self.layers:
            yield from blk.linears()
        yield "lm_head", self.lm_head

    def register_pages(self, kv_pool) -> None:
        for blk in self.layers:
            if isinstance(blk.mixer, NemochonkAttention):
                blk.mixer.register(kv_pool)

    def register_state(self, state_pool) -> None:
        return None

    def forward_extras(self):
        return NemochonkExtras(self)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, ctx: ForwardContext | None = None) -> ForwardResult:
        if ctx is None:
            ctx = scratch_prefill_context(input_ids.shape[0], input_ids.device)
        x = F.embedding(input_ids, self.embed)
        if ctx.media_rows is not None and ctx.media_embeds is not None and ctx.media_rows.numel():
            x[ctx.media_rows] = ctx.media_embeds.to(x.dtype)
        streams = x.repeat(1, self.num_streams).contiguous()

        wanted = set(ctx.feature_request.layers)
        features = {} if wanted else None
        captured = [] if ctx.capture else None

        block_in = None
        n = len(self.layers)
        final_reads = (self.final_readout.read_logit, self.final_norm_w, None, None)
        for i, blk in enumerate(self.layers):
            next_reads = self.layers[i + 1].input_reads() if i + 1 < n else final_reads
            streams, block_in = blk.forward(streams, block_in, ctx, next_reads)
            if features is not None and i in wanted:
                features[i] = streams[:, :self.target.hidden_size].clone()
            if captured is not None:
                captured.append((streams.clone(), None))

        norm_out = block_in[0] if isinstance(block_in, tuple) else block_in
        result: ForwardResult = {"norm": norm_out}
        if features is not None:
            result["features"] = features
        if captured is not None:
            result["layers"] = captured
        return result

    @torch.inference_mode()
    def logits(self, norm: torch.Tensor) -> torch.Tensor:
        return self.lm_head(norm)
