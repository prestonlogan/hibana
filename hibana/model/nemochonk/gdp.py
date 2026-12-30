"""Gated DeltaProduct (GDP) linear-attention layer (32 of 40 trunk blocks) for NemoChonk-Nano.

24 QK heads x 128, 24 V heads x 64, conv kernel 4, 3 Householder updates per token,
output gate with norm_before_gate=False (rmsnorm(x * silu(gate)), group_size=64).
"""

from __future__ import annotations

import os

import torch

_GDP_SEL_MASKS = [None]  # Trial 236: lazily loaded sensitivity masks (results/gdp_sel_masks.npz)
_GDP_GPTQ_CACHE: dict[str, tuple[dict, list[int]]] = {}
import triton
import triton.language as tl

from hibana.cache.state_pool import CONV_STATE_LEN
from hibana.engine.context import ForwardContext
from hibana.kernels import gdp_verify
from hibana.kernels.conv1d import causal_conv1d_fn, causal_conv1d_update
from hibana.kernels.fla.chunk import chunk_gated_delta_rule
from hibana.kernels.verify_conv import verify_convolve
from hibana.model.gdn_plan import checkpoint_segments, prepare_gdn_prefill
from hibana.model.nemochonk.linear import Bf16Linear, MxFp8Linear, fourbit_enabled


@triton.jit
def _gated_rms_norm_after_gate_kernel(
    x_ptr, z_ptr, w_ptr, out_ptr, sx_t, sz_t, so_t, eps,
    GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr,
):
    """Exact RMSNormGated(..., group_size=64, norm_before_gate=False, activation=silu):
    out = rmsnorm(x * silu(z)) * weight per 64-dim value head."""
    tok = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, GROUP_SIZE)
    off = grp * GROUP_SIZE + cols
    x = tl.load(x_ptr + tok * sx_t + off).to(tl.float32)
    z = tl.load(z_ptr + tok * sz_t + off).to(tl.float32)
    w = tl.load(w_ptr + off).to(tl.float32)
    y = x * (z * tl.sigmoid(z))
    var = tl.sum(y * y, axis=0) / GROUP_SIZE
    out = (y * tl.math.rsqrt(var + eps) * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + tok * so_t + off, out)


def gated_rms_norm_after_gate(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int = 64) -> torch.Tensor:
    t = x.shape[0]
    d = weight.shape[0]
    groups = d // group_size
    xf = x.reshape(t, d).contiguous()
    zf = z.reshape(t, d)
    out = torch.empty((t, d), dtype=x.dtype, device=x.device)
    if t > 0:
        if xf.is_cuda and xf.dtype == torch.bfloat16 and zf.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and group_size == 64:
            from hibana.kernels import nemochonk_ops
            return nemochonk_ops.gated_rms_norm_64(xf, zf, weight, eps)
        _gated_rms_norm_after_gate_kernel[(t, groups)](
            xf, zf, weight, out, xf.stride(0), zf.stride(0), out.stride(0), eps,
            GROUPS=groups, GROUP_SIZE=group_size, num_warps=2,
        )
    return out


SPLIT_CHECKPOINTS = os.environ.get("HIBANA_NEMOCHONK_SPLIT_CKPTS", "0") == "1"


class NemochonkGDP:
    """One GDP linear-attention mixer (all projections BF16 in the published checkpoint, optional NF12 decode)."""

    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target, *, use_nf12: bool = False):
        self.layer_id = layer_id
        self.device = device
        self.eps = target.rms_norm_eps
        self.num_k_heads = target.linear_num_key_heads  # 24
        self.num_v_heads = target.linear_num_value_heads  # 24
        self.head_k_dim = target.linear_key_head_dim  # 128
        self.head_v_dim = target.linear_value_head_dim  # 64
        self.num_h = target.linear_num_householder  # 3
        self.q_dim = self.num_k_heads * self.head_k_dim  # 3072
        self.k_dim = self.num_k_heads * self.num_h * self.head_k_dim  # 9216
        self.v_dim = self.num_v_heads * self.num_h * self.head_v_dim  # 4608
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim  # 16896
        self.out_dim = self.num_v_heads * self.head_v_dim  # 1536

        gdp_mxfp8 = os.environ.get("HIBANA_NEMOCHONK_GDP_MXFP8", "0") == "1"
        q4_gdp = (not gdp_mxfp8) and fourbit_enabled(prefix, "gdp")  # 4-bit main rows; the BF16 tail stays exact, and so does wo's format (no faster at 4 bits)
        if gdp_mxfp8:
            wqkv_bf = torch.cat([w.get(f"{prefix}.{k}.weight").to(device) for k in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")], dim=0)
            self.wqkv_gate = MxFp8Linear.from_bf16(wqkv_bf)
            del wqkv_bf
        else:
            gdp_q8asym = os.environ.get("HIBANA_NEMOCHONK_Q8G32_ASYM", "0") == "1"
            self.wqkv_gate = Bf16Linear.load(
                w, [f"{prefix}.wq.weight", f"{prefix}.wk.weight", f"{prefix}.wv.weight", f"{prefix}.wo_gate.weight", f"{prefix}.w_decay.weight", f"{prefix}.w_beta.weight"],
                device, use_nf12=use_nf12, use_q8asym=gdp_q8asym or q4_gdp,
                q8asym_tail=self.num_v_heads * (1 + self.num_h), q8asym_4bit=q4_gdp,
                q8asym_had_block=(int(os.environ.get("HIBANA_NEMOCHONK_GDP_HAD_BLOCK", "0") or 0) if q4_gdp else 0),
            )
        self.conv_weight = torch.cat([
            w.get(f"{prefix}.q_conv1d.weight"),
            w.get(f"{prefix}.k_conv1d.weight"),
            w.get(f"{prefix}.v_conv1d.weight"),
        ], dim=0).to(device).contiguous()  # [16896, 4] bf16
        self.A_log = w.get(f"{prefix}.decay.A_log").to(device=device, dtype=torch.float32).contiguous()
        self.dt_bias = w.get(f"{prefix}.decay.dt_bias").to(device=device, dtype=torch.float32).contiguous()
        self.o_norm_w = w.get(f"{prefix}.o_norm.weight").to(device).contiguous()  # [1536] bf16
        self.wo = MxFp8Linear.from_bf16(w.get(f"{prefix}.wo.weight").to(device)) if gdp_mxfp8 else Bf16Linear.load(w, [f"{prefix}.wo.weight"], device, use_nf12=use_nf12, use_q8asym=os.environ.get("HIBANA_NEMOCHONK_Q8G32_ASYM", "0") == "1")
        if not gdp_mxfp8 and os.environ.get("HIBANA_NEMOCHONK_GDP_MXFP8_PREFILL", "0") == "1":
            # Trial 192: prefill-only MXFP8 twins (decode paths untouched); quality-matched.
            self.wqkv_gate.mxfp8_twin = MxFp8Linear.from_bf16(self.wqkv_gate.weight)
            self.wo.mxfp8_twin = MxFp8Linear.from_bf16(self.wo.weight)
        if not gdp_mxfp8 and not q4_gdp and os.environ.get("HIBANA_NEMOCHONK_Q8_MIXED5", "0") == "1":  # no extra 6/5-bit copies on 4-bit layers
            # Trial 236: sensitivity-selective mixed levels on wqkv_gate (bottom-40% rows at 5 bits).
            import numpy as _np
            from hibana.kernels import q8g32_asym as _qa
            _masks = _GDP_SEL_MASKS[0]
            if _masks is None:
                _masks = _np.load("/workspace/nemochonk/results/gdp_sel_masks.npz")
                _GDP_SEL_MASKS[0] = _masks
            _sel = torch.from_numpy(_np.unpackbits(_masks[str(self.layer_id)])[:18432].astype(bool)).to(device)
            _lin = self.wqkv_gate
            _Wmain = _lin.weight[: _lin.q8asym.q.shape[0]]
            _c6, _sz6 = _qa.module().pack_q8g32_asym6(_Wmain.contiguous())
            _c5, _sz5 = _qa.module().pack_q8g32_asym5(_Wmain.contiguous())
            _top = torch.nonzero(~_sel).flatten()
            _bot = torch.nonzero(_sel).flatten()
            _lin.q8asym.mp6 = _qa._packB_bytes(_c6[_top], 6)
            _lin.q8asym.msz6 = _sz6[_top]
            _lin.q8asym.mp5 = _qa._packB_bytes(_c5[_bot], 5)
            _lin.q8asym.msz5 = _sz5[_bot]
            _lin.q8asym.perm = torch.cat([_top, _bot])
        if not gdp_mxfp8 and not q4_gdp and os.environ.get("HIBANA_NEMOCHONK_Q8_G64", "0") == "1":
            # Trial 243: group-64 packed-6 on wqkv_gate (scales once per 64 weights).
            from hibana.kernels import q8g32_asym as _qa2
            _lin2 = self.wqkv_gate
            _Wm2 = _lin2.weight[: _lin2.q8asym.q.shape[0]]
            _cg, _szg = _qa2.module().pack_q8g32_asym6_g64(_Wm2.contiguous())
            _lin2.q8asym.p6g64 = _qa2._packB_bytes(_cg, 6)
            _lin2.q8asym.sz6g64 = _szg
        _gptq_spec = os.environ.get("HIBANA_NEMOCHONK_GDP_GPTQ", "6").strip()
        if not gdp_mxfp8 and not q4_gdp and _gptq_spec and _gptq_spec not in ("0", "off") and self.wqkv_gate.q8asym is not None:
            import json as _json
            _base = os.environ.get("HIBANA_NEMOCHONK_GDP_GPTQ_DIR") or os.path.expanduser("~/experiments/nemochonk-prose-goal")
            _qa = self.wqkv_gate.q8asym
            if _gptq_spec.startswith("mix:"):
                _n6_s, _n4_s = _gptq_spec[4:].split(",")
                _n6, _n4 = int(_n6_s), int(_n4_s)
                if _n6 < 0 or _n4 < 0 or _n6 + _n4 > 32:
                    raise ValueError(f"Invalid HIBANA_NEMOCHONK_GDP_GPTQ={_gptq_spec!r}")
                _ckey_r = f"{_base}:rank5"
                if _ckey_r not in _GDP_GPTQ_CACHE:
                    _st = _json.load(open(f"{_base}/results/t4_gptq_stats.json"))
                    _rk5 = [r["layer_id"] for r in sorted(_st["layers"], key=lambda r: r["gptq5_rel_H"], reverse=True)]
                    _GDP_GPTQ_CACHE[_ckey_r] = ({}, _rk5)
                _, _rk = _GDP_GPTQ_CACHE[_ckey_r]
                _top6 = set(_rk[:_n6]) if _n6 > 0 else set()
                _bot4 = set(_rk[-_n4:]) if _n4 > 0 else set()
                _bits = 6 if self.layer_id in _top6 else (4 if self.layer_id in _bot4 else 5)
                _ckey = f"{_base}:{_bits}"
                if _ckey not in _GDP_GPTQ_CACHE:
                    _pt = torch.load(f"{_base}/caches/gdp_gptq{_bits}.pt", weights_only=False)
                    _GDP_GPTQ_CACHE[_ckey] = (_pt, _rk)
                _pt, _ = _GDP_GPTQ_CACHE[_ckey]
                _skip = set()
            else:
                _parts = _gptq_spec.split(":")
                _bits = int(_parts[0])
                _keep_k = int(_parts[1][1:]) if (len(_parts) > 1 and _parts[1].startswith("k")) else 0
                _ckey = f"{_base}:{_bits}"
                if _ckey not in _GDP_GPTQ_CACHE:
                    _pt = torch.load(f"{_base}/caches/gdp_gptq{_bits}.pt", weights_only=False)
                    _st = _json.load(open(f"{_base}/results/t4_gptq_stats.json"))
                    _rkey = "gptq5_rel_H" if _bits == 6 else f"gptq{_bits}_rel_H"
                    _rk = [r["layer_id"] for r in sorted(_st["layers"], key=lambda r: r[_rkey], reverse=True)]
                    _GDP_GPTQ_CACHE[_ckey] = (_pt, _rk)
                _pt, _rk = _GDP_GPTQ_CACHE[_ckey]
                _skip = set(_rk[:_keep_k]) if _keep_k > 0 else set()
            if self.layer_id in _pt and self.layer_id not in _skip:
                _e = _pt[self.layer_id]
                if _bits == 4:
                    _qa.p4 = _e["p4"].to(device=device, non_blocking=True).contiguous()
                    _qa.sz4 = _e["sz4"].to(device=device, non_blocking=True).contiguous()
                    _qa.had_b = 0
                    _qa.p5 = None
                    _qa.sz5 = None
                    _qa.p6 = None
                    _qa.sz6 = None
                elif _bits == 5:
                    _qa.p5 = _e["p5"].to(device=device, non_blocking=True).contiguous()
                    _qa.sz5 = _e["sz5"].to(device=device, non_blocking=True).contiguous()
                    _qa.p4 = None
                    _qa.sz4 = None
                    _qa.p6 = None
                    _qa.sz6 = None
                elif _bits == 6:
                    _qa.p6 = _e["p6"].to(device=device, non_blocking=True).contiguous()
                    _qa.sz6 = _e["sz6"].to(device=device, non_blocking=True).contiguous()
                    _qa.p4 = None
                    _qa.sz4 = None
                    _qa.p5 = None
                    _qa.sz5 = None
        self._scratch_conv: torch.Tensor | None = None
        self._scratch_ssm: torch.Tensor | None = None

    @property
    def bytes(self) -> int:
        return (self.wqkv_gate.bytes + self.wo.bytes
                + self.conv_weight.numel() * 2 + self.A_log.numel() * 4 + self.dt_bias.numel() * 4)

    def linears(self, prefix: str):
        yield f"{prefix}.wqkv_gate", self.wqkv_gate
        yield f"{prefix}.wo", self.wo

    def _states(self, ctx: ForwardContext | None):
        if ctx is not None and ctx.state_pool is not None:
            return ctx.state_pool.conv[self.layer_id], ctx.state_pool.ssm[self.layer_id]
        if self._scratch_conv is None:
            self._scratch_conv = torch.zeros((1, self.conv_dim, CONV_STATE_LEN), dtype=torch.bfloat16, device=self.device)
            self._scratch_ssm = torch.zeros((1, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=torch.float32, device=self.device)
        self._scratch_conv.zero_()
        self._scratch_ssm.zero_()
        return self._scratch_conv, self._scratch_ssm

    def _split_qkv(self, mixed_qkv: torch.Tensor):
        t = mixed_qkv.shape[0]
        q, k, v = mixed_qkv.split([self.q_dim, self.k_dim, self.v_dim], dim=-1)
        return (
            q.view(t, self.num_k_heads, self.head_k_dim),
            k.view(t, self.num_k_heads, self.num_h, self.head_k_dim),
            v.view(t, self.num_v_heads, self.num_h, self.head_v_dim),
        )

    def _project(self, x: torch.Tensor):
        qkvg = self.wqkv_gate(x)
        c_end = self.conv_dim
        g_end = c_end + self.out_dim
        d_end = g_end + self.num_v_heads
        mixed_qkv = qkvg[:, :c_end]
        gate = qkvg[:, c_end:g_end]
        decay = qkvg[:, g_end:d_end]
        beta = qkvg[:, d_end:].view(-1, self.num_v_heads, self.num_h)
        return mixed_qkv, gate, decay, beta

    def _finish(self, core: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        normed = gated_rms_norm_after_gate(core, gate, self.o_norm_w, self.eps, self.head_v_dim)
        return self.wo(normed)

    def _prefill(self, x: torch.Tensor, ctx: ForwardContext | None) -> torch.Tensor:
        mixed_qkv, gate, decay, beta = self._project(x)
        t = mixed_qkv.shape[0]
        conv_states, ssm_states = self._states(ctx)
        plan = prepare_gdn_prefill(ctx, t, x.device)
        for slot, end, _ in plan.checkpoints:
            conv_states[slot] = mixed_qkv[end - CONV_STATE_LEN:end].transpose(0, 1)

        from hibana.kernels import b12x_gdp
        split_ckpts = SPLIT_CHECKPOINTS and not plan.b12x_ckpt_ok and len(plan.seq_lens) == 1 and plan.slot_cpu >= 0
        use_b12x = t >= b12x_gdp.MIN_TOKENS and (plan.b12x_ckpt_ok or split_ckpts) and mixed_qkv.is_cuda
        if use_b12x:
            # Write q, k, v as three contiguous row-major blocks directly from conv1d (zero copies before/after).
            conv_out = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1), self.conv_weight, activation="silu",
                conv_states=conv_states, has_initial_state=plan.has_initial_state,
                cache_indices=plan.cache_indices, query_start_loc=plan.query_start_loc,
                seq_lens_cpu=plan.seq_lens,
                key_dim=self.q_dim, k_dim=self.k_dim,
            )
            flat = conv_out.transpose(0, 1).reshape(-1)
            q_end = t * self.q_dim
            k_end = q_end + t * self.k_dim
            q = flat[:q_end].view(t, self.num_k_heads, self.head_k_dim)
            k = flat[q_end:k_end].view(t, self.num_k_heads, self.num_h, self.head_k_dim)
            v = flat[k_end:].view(t, self.num_v_heads, self.num_h, self.head_v_dim)
            if not split_ckpts:
                core = b12x_gdp.gdp_prefill_with_plan(
                    q, k, v, decay, beta, self.A_log, self.dt_bias, ssm_states, plan,
                )
            else:  # the b12x kernel saves one checkpoint per call, so run up to each earlier checkpoint and copy the state
                parts = []
                for part in checkpoint_segments(plan):
                    a, b = part.start, part.end
                    parts.append(b12x_gdp.gdp_prefill_with_plan(
                        q[a:b], k[a:b], v[a:b], decay[a:b], beta[a:b], self.A_log, self.dt_bias, ssm_states, part,
                    ))
                    for slot in part.copy_to:
                        ssm_states[slot].copy_(ssm_states[part.slot])
                core = torch.cat(parts)
            return self._finish(core, gate)

        mixed_qkv = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1), self.conv_weight, activation="silu",
            conv_states=conv_states, has_initial_state=plan.has_initial_state,
            cache_indices=plan.cache_indices, query_start_loc=plan.query_start_loc,
            seq_lens_cpu=plan.seq_lens,
        ).transpose(0, 1)

        q, k, v = self._split_qkv(mixed_qkv)
        # Log decay in FP32: -exp(A_log) * softplus(decay + dt_bias)
        g_in = decay.float() + self.dt_bias[None, :]
        sp = torch.where(g_in <= 20.0, torch.log1p(torch.exp(g_in)), g_in)
        g = (-torch.exp(self.A_log)[None, :] * sp)  # [T, 24] fp32
        beta_sig = torch.sigmoid(beta.float())  # [T, 24, 3] fp32

        from hibana.kernels.gdp_prefill import BT as GDP_BT, gdp_prefill
        has_ckpts = bool(plan.checkpoints and ctx is not None)
        res = gdp_prefill(
            q, k, v, g, beta_sig,
            initial_state=ssm_states, initial_state_indices=plan.cache_indices,
            has_initial_state=plan.has_initial_state, cu_seqlens=plan.query_start_loc,
            inplace_state=True, return_chunk_states=has_ckpts, stable_numerics=False,
            save_stride_chunks=max(1, plan.checkpoint_interval // GDP_BT),
        )
        if has_ckpts:
            core, h_chunks = res
            bt = int(GDP_BT)
            offsets = [0]
            for n in plan.seq_lens:
                offsets.append(offsets[-1] + (n + bt - 1) // bt)
            prefixes = tuple(ctx.seq_prefix_lens) if ctx.batched else (ctx.prefix_len,)
            cseqs = ctx.checkpoint_seqs if ctx.batched else [0] * len(ctx.checkpoint_slots)
            for pos, slot, seq_i in zip(ctx.checkpoint_positions, ctx.checkpoint_slots, cseqs):
                local = pos - prefixes[seq_i]
                ssm_states[slot] = h_chunks[offsets[seq_i] + local // bt].to(ssm_states.dtype)
        else:
            core = res
        return self._finish(core, gate)

    def _decode(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        mixed_qkv, gate, decay, beta = self._project(x)
        mixed_qkv = mixed_qkv.contiguous()
        conv_states, ssm_states = self._states(ctx)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv, conv_states, self.conv_weight, "silu",
            conv_state_indices=ctx.slots,
        )
        q, k, v = self._split_qkv(mixed_qkv)
        core = gdp_verify.recurrent(
            q, k, v, decay, beta, self.A_log, self.dt_bias,
            ssm_states, ctx.slots, inplace_state=True,
        )
        return self._finish(core, gate)

    def _verify(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        mixed_qkv, gate, decay, beta = self._project(x)
        conv_states, ssm_states = self._states(ctx)
        windows = ctx.verify_conv_windows[self.layer_id]
        mixed_qkv = verify_convolve(
            mixed_qkv, conv_states, self.conv_weight, ctx.seq_slots, windows,
            ctx.verify_steps, rows_seq=ctx.verify_rows_seq, rows_pos=ctx.verify_rows_pos,
        )
        q, k, v = self._split_qkv(mixed_qkv)
        core = gdp_verify.recurrent(
            q, k, v, decay, beta, self.A_log, self.dt_bias,
            ssm_states, ctx.seq_slots, cu_seqlens=ctx.cu_seqlens,
            inter_ssm=ctx.inter_ssm[self.layer_id], inter_indices=ctx.verify_scratch,
            inplace_state=False,
        )
        return self._finish(core, gate)

    def forward(self, x: torch.Tensor, ctx: ForwardContext | None = None) -> torch.Tensor:
        if ctx is None or ctx.mode == "prefill":
            return self._prefill(x, ctx)
        if ctx.mode == "decode":
            return self._decode(x, ctx)
        return self._verify(x, ctx)
