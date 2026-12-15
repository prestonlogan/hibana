# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's Gated DeltaNet: the 27B's kernels and state handling with FP8-at-load projections
and a sigmoid output gate (`output_gate_type`)."""

from __future__ import annotations

import os

import torch

_SIDE_FIX = os.environ.get("HIBANA_GDN_SIDE_FIX", "0") == "1"

from hibana.kernels.fla.layernorm_gated import rms_norm_gated
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.gdn import GatedDeltaNet
from hibana.weights.sharding import ROW_PARALLEL, ColumnParallel


class FlashNextGdn(GatedDeltaNet):
    cuda_verify = True  # SM120/121 CUDA verify recurrence and bit-exact commit (kernels/gdn_verify.py)

    def __init__(self, w, prefix: str, layer_id: int, device: torch.device, target, precision: str):  # noqa: D107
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
        if precision == "nvfp4" or (precision == "fp8" and os.environ.get("HIBANA_GDN_FUSE_QKVZ", "0") == "1"):
            self.in_qkvz = TrunkLinear.load(w, [f"{prefix}.in_proj_qkv.weight", f"{prefix}.in_proj_z.weight"], device, precision,
                                            ColumnParallel((self.key_dim, self.key_dim, self.value_dim, self.value_dim)))
            self.in_qkv = None
            self.in_z = None
        else:
            self.in_qkvz = None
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
        self._ev_fork = torch.cuda.Event() if device.type == "cuda" else None
        self._ev_join = torch.cuda.Event() if device.type == "cuda" else None

    @property
    def bytes(self) -> int:
        qkvz = self.in_qkvz.bytes if self.in_qkvz is not None else self.in_qkv.bytes + self.in_z.bytes
        return qkvz + self.out.bytes + (self.in_ba.numel() + self.conv_weight.numel()) * 2

    @property
    def input_scale(self):
        return None

    def _project_ba(self, x):
        from hibana.engine.config import current
        cfg = current()
        rows = x.reshape(-1, x.shape[-1]).shape[0]
        if (x.is_cuda and x.dtype == torch.bfloat16 and 1 <= rows <= 16 and not cfg.stable_numerics
                and x.shape[-1] % 128 == 0 and self.in_ba.shape[0] % 16 == 0):
            from hibana.kernels import flashnext_fast
            ba = flashnext_fast.bf16_small_gemm(x.reshape(rows, -1), self.in_ba).reshape(*x.shape[:-1], self.in_ba.shape[0])
            return ba.split([self.num_v_heads, self.num_v_heads], dim=-1)
        if (cfg.trunk_tc_rows >= rows > 4 and not cfg.stable_numerics
                and x.shape[-1] % 256 == 0 and self.in_ba.shape[0] % 16 == 0 and x.dtype == torch.bfloat16):
            from hibana.kernels import inkling
            ba = inkling.qkv(x.reshape(rows, -1).contiguous(), self.in_ba).reshape(*x.shape[:-1], self.in_ba.shape[0])
            return ba.split([self.num_v_heads, self.num_v_heads], dim=-1)
        return super()._project_ba(x)

    def _project(self, x: torch.Tensor, x_q: torch.Tensor | None = None):
        rows = x.reshape(-1, x.shape[-1]).shape[0]
        if self.in_qkvz is not None and x.is_cuda and rows <= 16 and self._ev_fork is not None:
            from hibana.model.flashnext.moe import MoeLayer
            streams = getattr(MoeLayer, "_aux_streams", {})
            aux_stream = streams.get(x.device)
            if aux_stream is None and _SIDE_FIX:  # HIBANA_GDN_SIDE_FIX: the streams are keyed "cuda", x.device is "cuda:0"
                here = x.device.index if x.device.index is not None else torch.cuda.current_device()
                aux_stream = next((st for dev, st in streams.items() if dev.type == "cuda"
                                   and (dev.index if dev.index is not None else torch.cuda.current_device()) == here), None)
            if aux_stream is not None:
                main_stream = torch.cuda.current_stream(x.device)
                x.record_stream(aux_stream)
                self._ev_fork.record(main_stream)
                aux_stream.wait_event(self._ev_fork)
                with torch.cuda.stream(aux_stream):
                    b, a = self._project_ba(x)
                b.record_stream(main_stream)
                a.record_stream(main_stream)
                self._ev_join.record(aux_stream)
                mixed_qkv, z = self.in_qkvz.split2(x, self.conv_dim, self.value_dim)
                main_stream.wait_event(self._ev_join)
                return mixed_qkv, z, b, a
        if self.in_qkvz is not None:
            mixed_qkv, z = self.in_qkvz.split2(x, self.conv_dim, self.value_dim)
        elif self.in_qkv._uses_w3(rows) and self.in_z._uses_w3(rows):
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
