# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's published DFlash2 drafter: `ParallelDraftModel`'s backbone and selector with its projections in the
checkpoint's NVFP4 weights under BF16 activations."""

from __future__ import annotations

import torch
from safetensors import safe_open

from hibana.model.muse.linear import PackedLinear
from hibana.model.parallel_draft import ParallelDraftModel

# the served name -> its projections, stacked when they share a tensor scale
FUSED = {"self_attn.kv": ("self_attn.k_proj", "self_attn.v_proj"), "mlp.gate_up": ("mlp.gate_proj", "mlp.up_proj")}


class _Tensors:
    """`PackedLinear.load`'s view of the open checkpoint."""

    def __init__(self, source):
        self.get = lambda name: source.get_tensor(name).clone()


class MuseDraftModel(ParallelDraftModel):
    def __init__(self, snapshot, target, max_context, *, precision="bf16"):
        if precision != "bf16":
            raise ValueError("Muse Glimmer's drafter serves its published NVFP4 weights; draft precision must be bf16")
        super().__init__(snapshot, target, max_context, precision=precision)
        self.packed = {}
        with safe_open(str(snapshot / "model.safetensors"), framework="pt", device="cpu") as source:
            names = {n.removesuffix(".weight_scale") for n in source.keys() if n.endswith(".weight_scale")}
            groups = {"fc.weight": ("fc",)}
            for layer in range(self.layers):
                p = f"layers.{layer}."
                groups |= {p + out: tuple(p + m for m in members) for out, members in FUSED.items()}
                groups |= {f"{p}{m}.weight": (p + m,) for m in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")}
            if {n for members in groups.values() for n in members} != names:
                raise ValueError("unexpected quantized tensors in the Muse Glimmer draft")
            for out, members in groups.items():
                gains = {float(source.get_tensor(m + ".weight_scale_2")) for m in members}
                parts = [members] if len(gains) == 1 else [(m,) for m in members]
                self.packed[out] = [PackedLinear.load(_Tensors(source), part, self.device) for part in parts]

    @staticmethod
    def read_weights(snapshot, cfg):
        """The tensors beside the packed projections."""
        with safe_open(str(snapshot / "model.safetensors"), framework="pt", device="cpu") as source:
            names = set(source.keys())
            packed = {n.removesuffix("_scale") for n in names if n.endswith(".weight_scale")}
            return {n: source.get_tensor(n).clone() for n in names if n not in packed and not n.endswith((".weight_scale", ".weight_scale_2"))}

    def _linear(self, x, name):
        if name not in self.packed:
            return super()._linear(x, name)
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        return torch.cat([part(rows) for part in self.packed[name]], -1).view(*x.shape[:-1], -1)

    @property
    def bytes(self):
        return super().bytes + sum(part.bytes for parts in self.packed.values() for part in parts)

    @property
    def feature_width(self) -> int:
        return self.packed["fc.weight"][0].in_features // len(self.features)
