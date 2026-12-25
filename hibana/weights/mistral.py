# SPDX-License-Identifier: Apache-2.0
"""Mistral consolidated safetensors streaming loader and BF16 -> MXFP8 quantization helpers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from safetensors import safe_open

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0
FP8_MIN = torch.finfo(torch.float8_e4m3fn).min  # -448.0


def drop_page_cache(path: Path) -> None:
    """Advise the OS to drop `path`'s pages from the page cache (`POSIX_FADV_DONTNEED`)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def snapshot_identity(snap: Path) -> str:
    """Hash `params.json`, `consolidated.safetensors.index.json`, and every named shard by size and mtime."""
    index = json.loads((snap / "consolidated.safetensors.index.json").read_text())
    h = hashlib.sha256()
    for name in ("params.json", "consolidated.safetensors.index.json", *sorted(set(index["weight_map"].values()))):
        st = (snap / name).stat()
        h.update(f"{name}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert positive power-of-two FP32 `qscale_weight` values into E8M0 `uint8` exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if scale_f32.device.type == "cpu":
        if not bool(torch.all((bits & 0x807FFFFF) == 0).item()):
            raise ValueError("MXFP8 qscale_weight must contain positive powers of 2")
        exp = (bits >> 23) & 0xFF
        if not bool(torch.all((exp >= 1) & (exp <= 254)).item()):
            raise ValueError("MXFP8 scale exponent out of E8M0 range [1, 254]")
        return exp.to(torch.uint8)
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def quantize_weight_to_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 `weight [N, K]` using its FP32 or E8M0 `uint8` block `scale [N, K // 32]`."""
    m, n = scale.shape
    if weight.ndim != 2 or weight.shape[0] % m != 0 or weight.shape[1] % n != 0:
        raise ValueError(f"weight shape {tuple(weight.shape)} is not divisible by scale shape {tuple(scale.shape)}")
    if scale.device != weight.device:
        scale = scale.to(weight.device)
    if scale.dtype == torch.uint8:
        e8m0 = scale.contiguous()
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale.float()
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.float().view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    qweight = scaled.clamp(FP8_MIN, FP8_MAX).to(torch.float8_e4m3fn)
    return qweight, e8m0


def dequantize_mxfp8_weight(
    qweight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize MXFP8 `qweight [N, K]` and E8M0 `uint8` (or FP32) `scale [m, n]` to `dtype`."""
    if scale.device != qweight.device:
        scale = scale.to(qweight.device)
    scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32) if scale.dtype == torch.uint8 else scale.float()
    m, n = scale_f32.shape
    bm, bn = qweight.shape[0] // m, qweight.shape[1] // n
    deq = qweight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(qweight).to(dtype)


class MistralWeights:
    """Streaming loader for `consolidated.safetensors.index.json` + consolidated shards.

    Each shard is closed and passed to `drop_page_cache(shard_path)` immediately after its tensors finish loading,
    preventing page-cache accumulation across multi-shard 63+ GB checkpoints.
    """

    def __init__(self, snap: Path):
        self.snap = Path(snap)
        index = json.loads((self.snap / "consolidated.safetensors.index.json").read_text())
        self._map: dict[str, str] = index["weight_map"]
        self._shard_tensors: dict[str, list[str]] = {}
        for name, shard in self._map.items():
            self._shard_tensors.setdefault(shard, []).append(name)

    def names(self) -> list[str]:
        return sorted(self._map)

    def __contains__(self, name: str) -> bool:
        return name in self._map

    def shards(self) -> list[Path]:
        """Shard paths in deterministic sorted order."""
        return [self.snap / s for s in sorted(self._shard_tensors)]

    def iter_shard(self, shard_path: Path, names: Iterable[str] | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream `(name, tensor)` from `shard_path`, dropping its OS page cache immediately after closing."""
        shard_path = Path(shard_path)
        wanted = set(names) if names is not None else None
        shard_names = self._shard_tensors.get(shard_path.name)
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                keys = shard_names if shard_names is not None else list(f.keys())
                for name in keys:
                    if wanted is not None and name not in wanted:
                        continue
                    yield name, f.get_tensor(name).clone()
        finally:
            drop_page_cache(shard_path)

    def iter_tensors(self, names: Iterable[str] | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream `(name, tensor)` across all shards, dropping page cache immediately after each shard."""
        wanted = set(names) if names is not None else None
        for shard_path in self.shards():
            if wanted is not None:
                shard_keys = self._shard_tensors[shard_path.name]
                if not any(k in wanted for k in shard_keys):
                    continue
            yield from self.iter_shard(shard_path, wanted)
