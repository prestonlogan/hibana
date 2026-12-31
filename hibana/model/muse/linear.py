# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's weight-only projections: the checkpoint's NVFP4 weights under BF16 activations, on FlashInfer's CuTe
DSL GEMM. Nothing quantizes activations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hibana.model.muse.config import PREFILL_CHUNK, PRODUCT_ROWS
from hibana.weights.modelopt import swizzle_block_scales

# (most rows, (tile, atom layout, dequantization prefetch)). Every tile gives the same bits, so the row count only picks
# the fastest; one compiled program serves every shape
TILES = ((16, ((16, 64, 128), (1, 2, 1), 0)),
         (64, ((32, 64, 128), (2, 2, 1), 1)),
         (None, ((64, 128, 128), (2, 2, 1), 1)))


def _kernel(tile, atoms, prefetch):
    from flashinfer.gemm.gemm_bf16_fp4_cute_dsl import _get_cute_dsl_bf16_fp4_gemm
    return _get_cute_dsl_bf16_fp4_gemm(tile, torch.bfloat16, torch.bfloat16, atoms, prefetch)


def compile_kernels() -> None:
    """Compile every tile while loading, so no request waits for one (FlashInfer caches them)."""
    for _, tile in TILES:
        _kernel(*tile)


@dataclass
class PackedLinear:
    weight: torch.Tensor  # [K / 16, 2 N] int32, FlashInfer's tiling of the checkpoint's codes
    scales: torch.Tensor  # [K / 16, N] uint8, the block scales as S0E5M3
    gain: torch.Tensor  # [1] FP32, the checkpoint's weight_scale_2

    @classmethod
    def load(cls, w, prefixes, device) -> PackedLinear:
        """The NVFP4 projections of one input, stacked: the checkpoint gives them one tensor scale. Rows are padded with
        zeros to the 128 the widest tile counts in."""
        from flashinfer import prepare_bf16_fp4_weights
        gains = [w.get(f"{p}.weight_scale_2").float().reshape(1) for p in prefixes]
        if any(g != gains[0] for g in gains):
            raise ValueError(f"fused NVFP4 projections must share weight_scale_2: {prefixes}")
        codes, scales = (torch.cat([w.get(f"{p}.{part}").to(device) for p in prefixes]) for part in ("weight", "weight_scale"))
        pad = -codes.shape[0] % 128
        if pad:
            codes, scales = (torch.cat([t, t.new_zeros((pad, t.shape[1]))]) for t in (codes, scales))
        swizzled = swizzle_block_scales(scales.view(torch.float8_e4m3fn)).view(torch.uint8)
        return cls(*prepare_bf16_fp4_weights(codes.contiguous(), swizzled, gains[0].to(device), backend="cute-dsl"))

    @property
    def out_features(self) -> int:
        return self.scales.shape[1]

    @property
    def in_features(self) -> int:
        return self.scales.shape[0] * 16

    @property
    def bytes(self) -> int:
        return self.weight.numel() * 4 + self.scales.numel()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features).contiguous()
        out = torch.empty((len(rows), self.out_features), dtype=torch.bfloat16, device=rows.device)
        piece = PRODUCT_ROWS.get(self.in_features, PREFILL_CHUNK)
        for part, result in zip(rows.split(piece), out.split(piece)):
            tile = next(tile for most, tile in TILES if most is None or len(part) <= most)
            _kernel(*tile)(part, self.weight, self.scales, result, self.gain)
        return out.view(*x.shape[:-1], -1)
