# SPDX-License-Identifier: Apache-2.0
"""Nemotron-H's Mamba-2 mixer (40 of the 88 blocks) on the engine's recurrent-layer contract.

FP8 in_proj -> z | xBC | dt; causal conv (kernel 4, bias, SiLU) over xBC; the SSD recurrence over 128 heads of 64
with 8 B/C groups of state 128 (`kernels/mamba2.py`); y * silu(z) normalized in groups of 1024, quantized into the
FP8 out_proj. The pool's conv state is [slots, 10240, 3] and its SSM state Mamba's [slots, heads, head dim, state]
FP32 (FP16 under HIBANA_SSM_STATE=fp16_sr, rounded stochastically on every store, keyed on the token position
and this layer's index among the Mamba layers; a per-window quantized byte row under int8 / int4), so prefix-cache
checkpoints, scratch slots and the SSD tier carry it as they carry the GDN's. Prefill continues
each sequence from its slot and writes interior checkpoints; decode advances the slot in place; verify leaves it and
records either every step's state (`snapshots`) or the compact inputs the accept step replays (`reconstruct`).
"""

from __future__ import annotations

import torch

from hibana.engine.context import ForwardContext
from hibana.kernels import mamba2, ops
from hibana.weights.modelopt import load_fp8_linear
from hibana.weights.sharding import ROW_PARALLEL, ColumnParallel


class NemotronMamba:
    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target, load_linear=load_fp8_linear):  # noqa: D107
        self.layer_id = layer_id
        self.index = list(target.gdn_layer_ids).index(layer_id)  # the stochastic rounding's layer key (`ssm_all` row)
        self.device = device
        g = lambda name: w.get(f"{prefix}.{name}").to(device)  # noqa: E731
        # Tensor parallel (`target` a rank's share): whole heads and their B/C groups per rank, so the recurrence, the
        # convolution and the gated norm's groups of 1024 stay local; out_proj is row-parallel (a partial sum).
        heads, groups, state = target.linear_num_value_heads, target.linear_num_key_heads, target.linear_key_head_dim
        inner, bc = heads * target.linear_value_head_dim, groups * state
        xbc, per_head, per_inner = ColumnParallel((inner, bc, bc)), ColumnParallel((heads,)), ColumnParallel((inner,))
        self.params = mamba2.prepare_params(xbc.rows(g("conv1d.weight")), xbc.rows(g("conv1d.bias")),
                                            per_head.rows(g("A_log")), per_head.rows(g("D")), per_head.rows(g("dt_bias")),
                                            per_inner.rows(g("norm.weight")), target.rms_norm_eps, groups=groups, state=state)
        # [z 8192 | x 8192 | B 1024 | C 1024 | dt 128, 4096] whole
        self.in_proj = load_linear(w, [f"{prefix}.in_proj"], device, ColumnParallel((inner, inner, bc, bc, heads)))
        self.out_proj = load_linear(w, [f"{prefix}.out_proj"], device, ROW_PARALLEL)
        self.d_inner = self.params.d_inner
        self._scratch = None

    @property
    def bytes(self) -> int:
        p = self.params
        return (self.in_proj.bytes + self.out_proj.bytes
                + sum(t.numel() * t.element_size() for t in (p.conv_weight, p.conv_bias, p.A, p.D, p.dt_bias, p.norm_weight)))

    @property
    def input_scale(self) -> torch.Tensor:
        return self.in_proj.input_scale

    def _states(self, ctx: ForwardContext | None):
        if ctx is not None and ctx.state_pool is not None:
            return ctx.state_pool.conv[self.layer_id], ctx.state_pool.ssm[self.layer_id]
        # Stand-alone use (parity tools): one private slot, cleared each call.
        if self._scratch is None:
            p = self.params
            self._scratch = (torch.zeros((1, p.conv_dim, 3), dtype=torch.bfloat16, device=self.device),
                             torch.zeros((1, p.heads, p.head_dim, p.state), dtype=torch.float32, device=self.device))
        for t in self._scratch:
            t.zero_()
        return self._scratch

    def _out(self, y: torch.Tensor, zxbcdt: torch.Tensor) -> torch.Tensor:
        x_q = mamba2.gated_rmsnorm(y, zxbcdt[:, :self.d_inner], self.params, self.out_proj.input_scale)
        if self.out_proj.input_scale is None:
            return self.out_proj(x_q)
        return ops.fp8_linear(None, self.out_proj, x_q=x_q)

    def forward(self, x: torch.Tensor, ctx: ForwardContext, x_q: torch.Tensor | None = None) -> torch.Tensor:
        zxbcdt = (self.in_proj(x) if self.in_proj.input_scale is None else ops.fp8_linear(x, self.in_proj, x_q=x_q))
        conv, ssm = self._states(ctx)
        pool = ctx.state_pool if ctx is not None else None
        window = getattr(pool, "window", None)
        storage = dict(layer=self.index,
                       window=(window.layout, window.layer[self.layer_id]) if window is not None else None)
        if ctx is None or ctx.mode == "prefill":
            normalized = mamba2.prefill(zxbcdt, self.params, conv, ssm,
                                        mamba2.prepare_prefill(ctx, x.shape[0], x.device),
                                        normalize=True, out_scale=self.out_proj.input_scale, **storage)
            if self.out_proj.input_scale is None:
                return self.out_proj(normalized)
            return ops.fp8_linear(None, self.out_proj, x_q=normalized)
        elif ctx.mode == "verify":
            y = mamba2.verify(zxbcdt, self.params, conv, ssm, ctx.seq_slots, ctx.verify_steps,
                              ctx.verify_conv_windows.get(self.layer_id),
                              snapshots=ctx.inter_ssm.get(self.layer_id), snapshot_indices=ctx.verify_scratch,
                              replay=ctx.verify_replay.get(self.layer_id), positions=ctx.positions, **storage)
        else:
            y = mamba2.decode(zxbcdt, self.params, conv, ssm, ctx.slots, ctx.positions, **storage)
        return self._out(y, zxbcdt)
