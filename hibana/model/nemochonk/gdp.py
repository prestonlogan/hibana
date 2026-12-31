"""Gated Delta Product (GDP, U=3 Householder) linear-attention mixer for NemoChonk."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hibana.engine.config import current
from hibana.engine.context import ForwardContext
from hibana.kernels import nf12, w3
from hibana.kernels.gdp import (
    causal_conv1d_rowmajor_split,
    gdp_decode,
    gdp_decode_prep,
    gdp_recurrence_w3,
    gdp_verify,
    rms_norm_gated,
    rms_norm_gated_w3,
)
from hibana.kernels.gdp_prefill import gdp_g_beta_fused, gdp_prefill
from hibana.kernels.mxfp8 import Mxfp8Linear, quantize_mxfp8
from hibana.model.gdn_plan import prepare_gdn_prefill
from hibana.model.nemochonk.config import exact_arithmetic


class NemoChonkGdp(nn.Module):
    """3-Householder Gated Delta Product layer matching Mistral NemoChonk weights."""

    def __init__(
        self,
        layer_id: int,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int = 4,
        num_householder: int = 3,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.conv_kernel_size = conv_kernel_size
        self.num_householder = num_householder
        self.eps = eps
        self.exact = exact_arithmetic(current())

        self.q_dim = num_k_heads * head_k_dim
        self.k_dim = num_k_heads * num_householder * head_k_dim
        self.v_dim = num_v_heads * num_householder * head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = num_v_heads * head_v_dim

        self.qkv_weight = nn.Parameter(torch.empty((self.conv_dim, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.z_weight = nn.Parameter(torch.empty((self.output_dim, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.w_decay_beta = nn.Parameter(
            torch.empty((num_v_heads * (1 + num_householder), hidden_size), dtype=torch.bfloat16), requires_grad=False
        )
        self.conv_weight = nn.Parameter(torch.empty((self.conv_dim, conv_kernel_size), dtype=torch.bfloat16), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros((num_v_heads,), dtype=torch.float32), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.zeros((num_v_heads,), dtype=torch.bfloat16), requires_grad=False)
        self.o_norm_weight = nn.Parameter(torch.ones((self.output_dim,), dtype=torch.bfloat16), requires_grad=False)
        self.out_weight = nn.Parameter(torch.empty((hidden_size, self.output_dim), dtype=torch.bfloat16), requires_grad=False)
        self.qkvzdb_weight: torch.Tensor | None = None
        self.qkvz_nf12: nf12.Nf12 | None = None
        self.out_nf12: nf12.Nf12 | None = None
        self.qkvz_fp8: Mxfp8Linear | None = None
        self.out_fp8: Mxfp8Linear | None = None
        self.qkvz_w3: w3.W3Weight | None = None
        self.out_w3: w3.W3Weight | None = None

    def uses_w3(self, t: int) -> bool:
        return self.qkvz_w3 is not None and 1 <= t <= w3.NARROW_ROWS and w3.enabled()

    def can_prequantize_input(self) -> bool:
        return self.qkvz_fp8 is not None and self.qkvz_fp8.weight_scale_swizzled is not None and (self.qkvz_fp8.in_features // 32) % 4 == 0

    def _pack_bf16_qkvzdb(self) -> torch.Tensor:
        if (
            self.qkvzdb_weight is not None and self.qkv_weight is not None and self.z_weight is not None
            and all(p.untyped_storage().data_ptr() == self.qkvzdb_weight.untyped_storage().data_ptr()
                    for p in (self.qkv_weight, self.z_weight, self.w_decay_beta))
        ):
            return self.qkvzdb_weight
        qkv_d, z_d = self.conv_dim, self.output_dim
        db_d = self.num_v_heads * (1 + self.num_householder)
        packed = torch.empty((qkv_d + z_d + db_d, self.hidden_size), dtype=self.qkv_weight.dtype, device=self.qkv_weight.device)
        packed[:qkv_d].copy_(self.qkv_weight.data)
        packed[qkv_d : qkv_d + z_d].copy_(self.z_weight.data)
        packed[qkv_d + z_d :].copy_(self.w_decay_beta.data)
        self.qkvzdb_weight = packed
        self.qkv_weight.data, self.z_weight.data, self.w_decay_beta.data = packed[:qkv_d], packed[qkv_d : qkv_d + z_d], packed[qkv_d + z_d :]
        return packed

    def pack_fused_projections(self, trunk: str = "bf16"):
        """Pack GDP projections according to `trunk` (`bf16`, `nf12`, or `fp8`)."""
        if trunk == "fp8":
            if self.qkvz_fp8 is not None and self.out_fp8 is not None:
                return self.qkvz_fp8
            if (
                self.qkv_weight is not None and self.z_weight is not None and self.out_weight is not None
                and self.qkv_weight.is_cuda and self.hidden_size % 32 == 0 and self.output_dim % 32 == 0
            ):
                qkvz = torch.cat([self.qkv_weight.data, self.z_weight.data], dim=0)
                self.qkvz_fp8 = Mxfp8Linear(*quantize_mxfp8(qkvz, swizzled=False))
                self.out_fp8 = Mxfp8Linear(*quantize_mxfp8(self.out_weight.data, swizzled=False))
                self.w_decay_beta = nn.Parameter(self.w_decay_beta.data.clone(), requires_grad=False)
                self.qkvzdb_weight = self.qkvz_nf12 = self.out_nf12 = None
                for name in ("qkv_weight", "z_weight", "out_weight"):
                    self.register_parameter(name, None)
                return self.qkvz_fp8
            return self._pack_bf16_qkvzdb()

        packed = self._pack_bf16_qkvzdb()
        if trunk == "nf12":
            if self.qkvz_nf12 is None and self.qkv_weight.is_cuda and self.hidden_size % 256 == 0:
                self.qkvz_nf12 = nf12.pack(torch.cat([self.qkv_weight.data, self.z_weight.data], dim=0), parts=(self.conv_dim, self.output_dim))
            if self.out_nf12 is None and self.out_weight.is_cuda and self.output_dim % 256 == 0:
                self.out_nf12 = nf12.pack(self.out_weight.data)
        return packed

    def set_o_norm_weight(self, w: torch.Tensor) -> None:
        if w.numel() == self.head_v_dim:
            self.o_norm_weight.data.copy_(w.reshape(1, self.head_v_dim).expand(self.num_v_heads, self.head_v_dim).reshape(-1))
        else:
            self.o_norm_weight.data.copy_(w)

    def _split_qkv(self, qkv: torch.Tensor, t: int):
        q_flat, k_flat, v_flat = qkv.split([self.q_dim, self.k_dim, self.v_dim], dim=-1)
        return (
            q_flat.reshape(t, self.num_k_heads, self.head_k_dim),
            k_flat.reshape(t, self.num_k_heads, self.num_householder, self.head_k_dim),
            v_flat.reshape(t, self.num_v_heads, self.num_householder, self.head_v_dim),
        )

    def _finish(self, core: torch.Tensor, z: torch.Tensor, t: int) -> torch.Tensor:
        if self.out_w3 is not None and 1 <= t <= w3.NARROW_ROWS and w3.enabled():
            if self.head_v_dim == 64 and core.is_cuda and z.is_cuda and self.o_norm_weight.is_cuda and self.output_dim % 64 == 0:
                xq, xs = rms_norm_gated_w3(core.reshape(t, self.output_dim), z, self.o_norm_weight, group_size=64, eps=self.eps)
                return w3.w3_linear(xq, self.out_w3, x_scale=xs)
            gated = rms_norm_gated(core.reshape(t, self.output_dim), z, self.o_norm_weight, group_size=self.head_v_dim, eps=self.eps)
            return w3.w3_linear(gated, self.out_w3)
        gated = rms_norm_gated(core.reshape(t, self.output_dim), z, self.o_norm_weight, group_size=self.head_v_dim, eps=self.eps)
        if self.out_fp8 is not None:
            return self.out_fp8(gated)
        if self.out_nf12 is not None and 1 <= t <= nf12.MAX_ROWS:
            return nf12.nf12_linear(gated, self.out_nf12)
        return F.linear(gated, self.out_weight)

    def _states(self, ctx: ForwardContext | None, device: torch.device):
        if ctx is not None and ctx.state_pool is not None:
            return ctx.state_pool.conv[self.layer_id], ctx.state_pool.ssm[self.layer_id]
        return (
            torch.zeros((1, self.conv_dim, self.conv_kernel_size - 1), dtype=torch.bfloat16, device=device),
            torch.zeros((1, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=torch.float32, device=device),
        )

    def _prep_qkvdb(
        self,
        x: torch.Tensor,
        conv_states: torch.Tensor,
        slots: torch.Tensor,
        *,
        prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        conv_windows=None,
        steps: int = 1,
        compact_raw: bool = False,
    ):
        t = x.shape[0]
        db_in = hidden = w_db = None
        if self.qkvz_w3 is not None and 1 <= t <= w3.NARROW_ROWS and w3.enabled():
            if prequantized is not None and prequantized[1].dtype == torch.float32:
                proj = w3.w3_linear(prequantized[0], self.qkvz_w3, x_scale=prequantized[1])
            else:
                proj = w3.w3_linear(x, self.qkvz_w3)
            mixed_qkv, z = proj[:, :self.conv_dim], proj[:, self.conv_dim :]
            hidden, w_db = x, self.w_decay_beta
        elif self.qkvz_nf12 is not None and 1 <= t <= nf12.MAX_ROWS:
            proj = nf12.nf12_linear(x, self.qkvz_nf12)
            mixed_qkv, z = proj[:, :self.conv_dim], proj[:, self.conv_dim :]
            hidden, w_db = x, self.w_decay_beta
        elif self.qkvz_fp8 is not None:
            pq = prequantized if (prequantized is not None and prequantized[1].dtype == torch.uint8 and self.can_prequantize_input()) else None
            proj = self.qkvz_fp8(x, prequantized=pq)
            mixed_qkv, z = proj[:, :self.conv_dim], proj[:, self.conv_dim :]
            hidden, w_db = x, self.w_decay_beta
        elif self.qkvzdb_weight is not None:
            proj = F.linear(x, self.qkvzdb_weight)
            mixed_qkv, z, db_in = proj[:, :self.conv_dim], proj[:, self.conv_dim : self.conv_dim + self.output_dim], proj[:, self.conv_dim + self.output_dim :]
        else:
            mixed_qkv, z = F.linear(x, self.qkv_weight), F.linear(x, self.z_weight)
            hidden, w_db = x, self.w_decay_beta

        qkv_conv, decay, beta_logits = gdp_decode_prep(
            mixed_qkv, conv_states, self.conv_weight, slots, hidden, w_db,
            num_heads=self.num_v_heads, num_householder=self.num_householder,
            conv_windows=conv_windows, steps=steps, inplace_conv=True, db_in=db_in,
            compact_raw=compact_raw,
        )
        return qkv_conv, z, decay, beta_logits

    def prefill(self, x: torch.Tensor, ctx: ForwardContext | None = None, *, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        t, device = x.shape[0], x.device
        if t == 0:
            return torch.empty((0, self.hidden_size), dtype=x.dtype, device=device)
        conv_states, ssm_states = self._states(ctx, device)
        plan = prepare_gdn_prefill(ctx, t, device)

        if self.qkvz_fp8 is not None:
            pq = prequantized if (prequantized is not None and prequantized[1].dtype == torch.uint8 and self.can_prequantize_input()) else None
            proj = self.qkvz_fp8(x, prequantized=pq)
            mixed_qkv, z, db = proj[:, :self.conv_dim], proj[:, self.conv_dim :], F.linear(x, self.w_decay_beta)
        elif self.qkvzdb_weight is not None:
            proj = F.linear(x, self.qkvzdb_weight)
            mixed_qkv, z, db = proj[:, :self.conv_dim], proj[:, self.conv_dim : self.conv_dim + self.output_dim], proj[:, self.conv_dim + self.output_dim :]
        else:
            mixed_qkv, z, db = F.linear(x, self.qkv_weight), F.linear(x, self.z_weight), F.linear(x, self.w_decay_beta)
        decay = db[:, :self.num_v_heads]
        beta_logits = db[:, self.num_v_heads :].view(t, self.num_v_heads, self.num_householder)

        conv_state_len = self.conv_kernel_size - 1
        for slot, end, _ in plan.checkpoints:
            conv_states[slot] = mixed_qkv[end - conv_state_len : end].transpose(0, 1)

        if not (self.conv_kernel_size == 4 and mixed_qkv.is_cuda and mixed_qkv.dtype == torch.bfloat16 and mixed_qkv.stride(-1) == 1):
            raise ValueError("GDP prefill needs a width-4 conv on CUDA BF16 rows")
        q_flat, k_flat, v_flat = causal_conv1d_rowmajor_split(
            mixed_qkv, self.conv_weight, conv_states=conv_states, cu_seqlens=plan.query_start_loc,
            seq_lens_cpu=plan.seq_lens, cache_indices=plan.cache_indices, has_initial_state=plan.has_initial_state,
            activation="silu", q_dim=self.q_dim, k_dim=self.k_dim, v_dim=self.v_dim,
        )
        q = q_flat.view(t, self.num_k_heads, self.head_k_dim)
        k = k_flat.view(t, self.num_k_heads, self.num_householder, self.head_k_dim)
        v = v_flat.view(t, self.num_v_heads, self.num_householder, self.head_v_dim)

        if not self.exact and decay.is_cuda and beta_logits.is_cuda:
            g, beta = gdp_g_beta_fused(decay, beta_logits, self.A_log, self.dt_bias)
        else:
            g = -torch.exp(self.A_log.float()) * F.softplus(decay.float() + self.dt_bias.float())
            beta = torch.sigmoid(beta_logits.float())

        res = gdp_prefill(
            q, k, v, g, beta, initial_state=ssm_states, initial_state_indices=plan.cache_indices,
            has_initial_state=plan.has_initial_state, cu_seqlens=plan.query_start_loc, seq_lens_cpu=plan.seq_lens,
            inplace_state=True, checkpoint_cu_starts=plan.checkpoint_cu_starts,
            checkpoint_every_n_tokens=plan.checkpoint_interval, checkpoint_count=plan.checkpoint_count,
            stable_numerics=self.exact,
        )
        if plan.checkpoint_count:
            core, snapshots = res
            ssm_states.index_copy_(0, plan.checkpoint_destinations, snapshots.index_select(0, plan.checkpoint_indices))
        else:
            core = res
        return self._finish(core, z, t)

    def _can_fuse_recurrence_w3(self, t: int, z: torch.Tensor) -> bool:
        return (
            self.out_w3 is not None
            and 1 <= t <= w3.NARROW_ROWS
            and w3.enabled()
            and self.head_v_dim == 64
            and z.is_cuda
            and self.o_norm_weight.is_cuda
            and self.output_dim % 64 == 0
        )

    def decode(self, x: torch.Tensor, ctx: ForwardContext, *, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        t = x.shape[0]
        conv_states, ssm_states = ctx.state_pool.conv[self.layer_id], ctx.state_pool.ssm[self.layer_id]
        qkv_conv, z, decay, beta_logits = self._prep_qkvdb(x, conv_states, ctx.slots, prequantized=prequantized)
        q, k, v = self._split_qkv(qkv_conv, t)
        if self._can_fuse_recurrence_w3(t, z):
            xq, xs = gdp_recurrence_w3(
                q, k, v, z, self.o_norm_weight, decay, beta_logits, self.A_log, self.dt_bias,
                ssm_states, ctx.slots, inplace_update=True, eps=self.eps,
            )
            return w3.w3_linear(xq, self.out_w3, x_scale=xs)
        core = gdp_decode(q, k, v, decay, beta_logits, self.A_log, self.dt_bias, ssm_states, ctx.slots)
        return self._finish(core, z, t)

    def verify(self, x: torch.Tensor, ctx: ForwardContext, *, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        t = x.shape[0]
        conv_states, ssm_states = ctx.state_pool.conv[self.layer_id], ctx.state_pool.ssm[self.layer_id]
        replay_kw = ctx.verify_replay.get(self.layer_id, {})
        compact_conv = bool(getattr(ctx.verify_replay, "compact_conv", False))
        conv_win = ctx.verify_conv_windows[self.layer_id]
        if compact_conv:
            if not (conv_win.is_cuda and conv_win.is_contiguous() and conv_win.ndim == 4 and conv_win.shape[3] == 3):
                raise ValueError(
                    f"compact_conv requires contiguous CUDA [B, steps, D, 3] verify_conv_windows, got "
                    f"device={conv_win.device} contiguous={conv_win.is_contiguous()} shape={tuple(conv_win.shape)}"
                )
            b_w, s_w, d_w, _ = conv_win.shape
            conv_win = conv_win.reshape(-1)[: b_w * s_w * d_w].view(b_w, s_w, d_w)
        qkv_conv, z, decay, beta_logits = self._prep_qkvdb(
            x, conv_states, ctx.seq_slots, prequantized=prequantized,
            conv_windows=conv_win, steps=ctx.verify_steps, compact_raw=compact_conv,
        )
        q, k, v = self._split_qkv(qkv_conv, t)
        inter_buf = ctx.inter_ssm.get(self.layer_id)
        if inter_buf is None and self._can_fuse_recurrence_w3(t, z):
            xq, xs = gdp_recurrence_w3(
                q, k, v, z, self.o_norm_weight, decay, beta_logits, self.A_log, self.dt_bias,
                ssm_states, ctx.seq_slots, inplace_update=False, eps=self.eps,
                intermediate_state_indices=ctx.verify_scratch, **replay_kw,
            )
            return w3.w3_linear(xq, self.out_w3, x_scale=xs)
        core = gdp_verify(
            q, k, v, decay, beta_logits, self.A_log, self.dt_bias, ssm_states, ctx.seq_slots,
            intermediate_states_buffer=inter_buf,
            intermediate_state_indices=ctx.verify_scratch, **replay_kw,
        )
        return self._finish(core, z, t)

    def forward(self, x: torch.Tensor, ctx: ForwardContext | None = None, *, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        if ctx is None or ctx.mode == "prefill":
            return self.prefill(x, ctx, prequantized=prequantized)
        if ctx.mode == "decode":
            return self.decode(x, ctx, prequantized=prequantized)
        if ctx.mode == "verify":
            return self.verify(x, ctx, prequantized=prequantized)
        raise ValueError(f"unsupported ForwardContext mode {ctx.mode!r}")
