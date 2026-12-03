# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's Gated DeltaNet: the 27B's kernels and state handling with FP8-at-load projections
and a sigmoid output gate (`output_gate_type`)."""

from __future__ import annotations

import torch

_GDN_Z_STREAM = None


def _get_gdn_z_stream(device: torch.device) -> torch.cuda.Stream:
    global _GDN_Z_STREAM
    if _GDN_Z_STREAM is None:
        _GDN_Z_STREAM = torch.cuda.Stream(device=device)
    return _GDN_Z_STREAM

from hibana.engine.config import current
from hibana.kernels.fla.layernorm_gated import rms_norm_gated
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.gdn import GatedDeltaNet
from hibana.weights.sharding import ROW_PARALLEL, ColumnParallel


class FlashNextGdn(GatedDeltaNet):
    cuda_verify = False  # the vendored Triton verify recurrence and replay

    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target, precision: str):  # noqa: D107
        self.conv_overlap = current().gdn_conv_overlap
        self.layer_id = layer_id
        self.device = device
        self.eps = target.rms_norm_eps
        self.num_k_heads = target.linear_num_key_heads
        self.num_v_heads = target.linear_num_value_heads
        self.head_k_dim = target.linear_key_head_dim
        self.head_v_dim = target.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.gate_activation = target.output_gate
        # Head counts are this rank's (`Target.shard`): every per-head tensor keeps its rows of q, k, v (and z, b,
        # a), whole heads of each, so a value head stays with its key head; out_proj is row-parallel.
        qkv_heads = ColumnParallel((self.key_dim, self.key_dim, self.value_dim))
        v_heads = ColumnParallel((self.num_v_heads,))
        self.in_qkv = TrunkLinear.load(w, [f"{prefix}.in_proj_qkv.weight"], device, precision, qkv_heads)  # [q | k | v] head-first
        self.in_z = TrunkLinear.load(w, [f"{prefix}.in_proj_z.weight"], device, precision, ColumnParallel((self.value_dim,)))
        self.in_ba = torch.cat([v_heads(w.get(f"{prefix}.in_proj_b.weight")), v_heads(w.get(f"{prefix}.in_proj_a.weight"))], dim=0).to(device)
        self.conv_weight = qkv_heads(w.get(f"{prefix}.conv1d.weight").view(-1, target.linear_conv_kernel)).contiguous().to(device)
        self.A_log = v_heads(w.get(f"{prefix}.A_log")).to(device).float().contiguous()
        self.dt_bias = v_heads(w.get(f"{prefix}.dt_bias")).to(device).contiguous()
        self.norm_weight = w.get(f"{prefix}.norm.weight").to(device).repeat(self.num_v_heads).contiguous()
        self.out = TrunkLinear.load(w, [f"{prefix}.out_proj.weight"], device, precision, ROW_PARALLEL)
        self._scratch_conv = None
        self._scratch_ssm = None

    @property
    def bytes(self) -> int:
        return self.in_qkv.bytes + self.in_z.bytes + self.out.bytes + (self.in_ba.numel() + self.conv_weight.numel()) * 2

    @property
    def input_scale(self):
        return None

    def _project(self, x: torch.Tensor, x_q: torch.Tensor | None = None):
        rows = x.reshape(-1, x.shape[-1]).shape[0]
        if self.in_qkv._uses_w3(rows) and self.in_z._uses_w3(rows):
            # both 3-bit copies read the same input: quantize it once (the bits each call's own quantization gives)
            from hibana.kernels import w3
            flat = x.reshape(-1, x.shape[-1]).contiguous()
            xq, xs = w3.quant_groups(flat)
            mixed_qkv = w3.w3_linear(xq, self.in_qkv.w3, xs).reshape(*x.shape[:-1], self.in_qkv.out_features)
            z = w3.w3_linear(xq, self.in_z.w3, xs).reshape(*x.shape[:-1], self.in_z.out_features)
        else:
            mixed_qkv = self.in_qkv(x)
            z = self.in_z(x)
        b, a = self._project_ba(x)
        return mixed_qkv, z, b, a

    def verify(self, x: torch.Tensor, ctx, x_q: torch.Tensor | None = None) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1]).shape[0]
        if not (x.is_cuda and self.in_qkv._uses_w3(rows) and self.in_z._uses_w3(rows) and self.conv_overlap):
            return super().verify(x, ctx, x_q)
        from hibana.kernels import w3
        from hibana.kernels.verify_conv import verify_convolve
        from hibana.model.gdn import _window, window_verify, gdn_verify, fused_sigmoid_gating_delta_rule_update
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        xq, xs = w3.quant_groups(flat)
        main = torch.cuda.current_stream(x.device)
        side = _get_gdn_z_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            z = w3.w3_linear(xq, self.in_z.w3, xs).reshape(*x.shape[:-1], self.in_z.out_features)
            b, a = self._project_ba(x)
        mixed_qkv = w3.w3_linear(xq, self.in_qkv.w3, xs).reshape(*x.shape[:-1], self.in_qkv.out_features)
        s_len = ctx.verify_steps
        ragged = ctx.verify_rows_seq is not None
        conv_states = ctx.state_pool.conv[self.layer_id]
        ssm_states = ctx.state_pool.ssm[self.layer_id]
        conv = verify_convolve(mixed_qkv, conv_states, self.conv_weight, ctx.seq_slots,
                               ctx.verify_conv_windows[self.layer_id], s_len,
                               rows_seq=ctx.verify_rows_seq, rows_pos=ctx.verify_rows_pos)
        q, k, v = self._split_heads(conv.reshape(1, mixed_qkv.shape[0], self.conv_dim))
        main.wait_stream(side)
        window = _window(ctx)
        if window is not None:
            ring = ctx.verify_replay[self.layer_id]
            core = window_verify(window.layout, window.layer[self.layer_id], q, k, v, a, b, self.A_log, self.dt_bias,
                                 ctx.seq_slots, s_len, ring["ring_k"], ring["ring_u"], ring["ring_g"],
                                 norm=self._window_norm(z), cu_seqlens=ctx.cu_seqlens if ragged else None)
            return self._window_out(core, z, x.shape[0], verify=True)
        cuda = self.cuda_verify and gdn_verify.supports(k, v, ssm_states)
        recurrence = gdn_verify.verify if cuda else fused_sigmoid_gating_delta_rule_update
        core = recurrence(
            A_log=self.A_log, dt_bias=self.dt_bias, softplus_beta=1.0, softplus_threshold=20.0,
            q=q, k=k, v=v, a=a, b=b,
            initial_state_source=ssm_states, initial_state_indices=ctx.seq_slots,
            use_qk_l2norm_in_kernel=True, cu_seqlens=ctx.cu_seqlens,
            disable_state_update=True,
            intermediate_states_buffer=ctx.inter_ssm.get(self.layer_id),
            intermediate_state_indices=ctx.verify_scratch,
            cache_steps=s_len,
            ring_uses_scratch=bool(ctx.verify_replay),
            **ctx.verify_replay.get(self.layer_id, {}),
        )
        return self._finish(core, z, x.shape[0], verify=True)

    def _window_norm(self, z):
        """The window kernel's epilogue: the gated RMS norm with this model's gate, then the input quantization of the out
        projection's 3-bit copy when this call uses it (E4M3 per 32-group, `w3.quant_groups`), else BF16."""
        z = z.reshape(-1, self.value_dim)
        groups = self.out.scale is not None and self.out._uses_w3(z.shape[0])
        return (z, self.norm_weight, self.eps, "groups" if groups else None, self.gate_activation)

    def _window_out(self, out, z, t, *, verify=False):
        if isinstance(out, tuple):  # the 3-bit copy's quantized input and its group scales
            from hibana.kernels import w3
            x_q, x_scale = out
            return w3.w3_linear(x_q, self.out.w3, x_scale)
        return self.out(out)

    def _finish(self, core: torch.Tensor, z: torch.Tensor, t: int, *, verify: bool = False) -> torch.Tensor:
        core = rms_norm_gated(
            x=core.reshape(t, self.value_dim), weight=self.norm_weight, z=z.reshape(t, self.value_dim),
            eps=self.eps, group_size=self.head_v_dim, activation=self.gate_activation,
        )
        return self.out(core)
