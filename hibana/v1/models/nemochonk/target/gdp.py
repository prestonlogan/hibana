"""The recurrent layers: a gated delta product with three Householder updates a token.

Prompts run Hibana's chunked kernels with FP32 gates, FP32 state and the stable recurrence. The writing step has its own
kernel (kernels/gdp_verify.py), which also keeps each verified row's inputs for the round to replay the accepted ones. A
slot's state is FP16, rounded at random in proportion so small updates survive on average."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hibana.cache.state_pool import CONV_STATE_LEN
from hibana.engine.context import ForwardContext
from hibana.kernels.conv1d import causal_conv1d_update
from hibana.kernels.gdp import causal_conv1d_rowmajor_split
from hibana.kernels.gdp_prefill import gdp_prefill
from hibana.v1.models.nemochonk.target.kernels import gdp_verify, nemochonk_ops
from hibana.v1.models.nemochonk.target.linear import Bf16Linear, requantized
from hibana.v1.models.nemochonk.target.prefill_plan import prefill_plan


class DeltaProduct:
    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target):
        self.layer_id = layer_id
        self.eps = target.rms_norm_eps
        self.k_heads, self.k_dim = target.linear_num_key_heads, target.linear_key_head_dim
        self.v_heads, self.v_dim = target.linear_num_value_heads, target.linear_value_head_dim
        self.updates = target.linear_num_householder
        q, k, v = (self.k_heads * self.k_dim, self.k_heads * self.updates * self.k_dim, self.v_heads * self.updates * self.v_dim)
        self.qkv_sizes = (q, k, v)
        gates = self.v_heads * (1 + self.updates)  # decay and beta: their rows stay BF16
        self.sizes = (q + k + v, self.v_heads * self.v_dim, self.v_heads, self.v_heads * self.updates)
        names = [f"{prefix}.{n}.weight" for n in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")]
        self.projection = Bf16Linear.load(w, names, device).add_asymmetric(
            exact_rows=gates, five_bit=requantized("gdp5", str(layer_id), device))
        self.conv = torch.cat([w.get(f"{prefix}.{n}_conv1d.weight") for n in "qkv"]).to(device).contiguous()
        self.A_log, self.dt_bias = (w.get(f"{prefix}.decay.{n}").to(device=device, dtype=torch.float32).contiguous()
                                    for n in ("A_log", "dt_bias"))
        self.norm = w.get(f"{prefix}.o_norm.weight").to(device).contiguous()
        self.o = Bf16Linear.load(w, [f"{prefix}.wo.weight"], device).add_asymmetric()

    @property
    def bytes(self) -> int:
        return self.projection.bytes + self.o.bytes + self.conv.numel() * 2 + (self.A_log.numel() + self.dt_bias.numel()) * 4

    def _heads(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        t = q.shape[0]
        return (q.view(t, self.k_heads, self.k_dim), k.view(t, self.k_heads, self.updates, self.k_dim),
                v.view(t, self.v_heads, self.updates, self.v_dim))

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        qkv, gate, decay, beta = self.projection(x).split(self.sizes, dim=-1)
        beta = beta.view(-1, self.v_heads, self.updates)
        step = {"prefill": self._prefill, "decode": self._decode, "verify": self._verify}[ctx.mode]
        rows = step(qkv, decay, beta, ctx.state_pool.conv[self.layer_id], ctx.state_pool.ssm[self.layer_id], ctx)
        normed = nemochonk_ops.gated_rms_norm_64(rows.reshape(x.shape[0], -1).contiguous(), gate, self.norm, self.eps)
        return self.o(normed)

    def _prefill(self, qkv, decay, beta, conv_states, states, ctx) -> torch.Tensor:
        plan = prefill_plan(ctx, qkv.shape[0], qkv.device)
        for slot, end in plan.conv_windows:
            conv_states[slot] = qkv[end - CONV_STATE_LEN:end].transpose(0, 1)
        q_dim, k_dim, v_dim = self.qkv_sizes
        rows = causal_conv1d_rowmajor_split(
            qkv, self.conv, conv_states=conv_states, cu_seqlens=plan.starts, seq_lens_cpu=plan.lengths, cache_indices=plan.slots,
            has_initial_state=plan.resumed, activation="silu", q_dim=q_dim, k_dim=k_dim, v_dim=v_dim)
        slots, n = plan.slots, plan.slots.numel()
        ends = states.index_select(0, slots).float()
        out = gdp_prefill(
            *self._heads(*rows), -torch.exp(self.A_log) * F.softplus(decay.float() + self.dt_bias), torch.sigmoid(beta.float()),
            initial_state=ends, initial_state_indices=torch.arange(n, dtype=torch.int32, device=qkv.device), has_initial_state=plan.resumed, cu_seqlens=plan.starts,
            seq_lens_cpu=plan.lengths, inplace_state=True, checkpoint_cu_starts=plan.snapshot_lookup,
            checkpoint_every_n_tokens=plan.interval, checkpoint_count=plan.snapshots, stable_numerics=True)
        if plan.snapshots:
            out, snapshots = out
            ends = torch.cat([ends, snapshots.index_select(0, plan.snapshot_rows)])
            slots = torch.cat([slots, plan.snapshot_slots.to(torch.int32)])
        gdp_verify.store(ends, states, slots, self.layer_id)
        return out

    def _decode(self, qkv, decay, beta, conv_states, states, ctx) -> torch.Tensor:
        qkv = causal_conv1d_update(qkv.contiguous(), conv_states, self.conv, "silu", conv_state_indices=ctx.slots)
        return gdp_verify.recurrent(*self._heads(*qkv.split(self.qkv_sizes, dim=-1)), decay, beta, self.A_log, self.dt_bias,
                                    states, ctx.slots, self.layer_id)

    def _verify(self, qkv, decay, beta, conv_states, states, ctx) -> torch.Tensor:
        qkv = nemochonk_ops.verify_convolve(qkv, conv_states, self.conv, ctx.seq_slots, ctx.verify_conv_windows[self.layer_id])
        return gdp_verify.recurrent(*self._heads(*qkv.split(self.qkv_sizes, dim=-1)), decay, beta, self.A_log, self.dt_bias,
                                    states, ctx.seq_slots, self.layer_id, ctx.verify_replay[self.layer_id])
