"""Stage-local checkpoint access with a bounded temporary working set on GB10.

The target tensors are copied once. A loader that first stacks every expert on
the device would need a second 5 GiB copy for the last layer of every stage.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from hibana.v1.models.glm54.target.layout import PREFIX

GIB = 1 << 30
_RESERVE_GROUP = ContextVar("reserve_group", default=None)


@contextmanager
def collective_memory_checks(group):
    """Use only around operations that check reserves in lockstep on every TP rank."""
    token = _RESERVE_GROUP.set(group)
    try:
        yield
    finally:
        _RESERVE_GROUP.reset(token)


def _collective_reserve(size, reserve_gib, group):
    # A local failure here would strand another rank in its next GPU gather.
    # Memory charged to a finished compiler can take a few seconds to return.
    with torch.inference_mode(False):
        for retry, delay in enumerate((0, 0, 1, 2, 4, 8)):
            if delay:
                time.sleep(delay)
            if retry:
                torch.cuda.empty_cache()
            local = torch.tensor([available(), size, int(reserve_gib * GIB)], dtype=torch.int64, device="cpu")
            rows = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
            dist.all_gather(rows, local, group=group)
            shortages = [
                f"rank {i} has {free / GIB:.2f} GiB, needs {alloc / GIB:.2f} + {keep / GIB:.2f} GiB"
                for i, (free, alloc, keep) in enumerate(row.tolist() for row in rows)
                if free < alloc + keep
            ]
            if not shortages:
                return
            detail = ", ".join(shortages)
            if not retry and dist.get_rank(group) == 0:
                print(f"TP memory check: {detail}", flush=True)
        raise MemoryError(detail)


def available() -> int:
    """Reclaimable system memory, including file-backed cache, on a Spark."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing in /proc/meminfo")


def require_memory(size: int, *, reserve_gib: float = 2.5):
    """Fail cleanly when another process has taken the expected headroom."""
    if "GLM54_RESERVE_GIB" in os.environ:
        reserve_gib = float(os.environ["GLM54_RESERVE_GIB"])
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError(f"GLM54_RESERVE_GIB must be finite and nonnegative (got {reserve_gib!r})")
    group = _RESERVE_GROUP.get()
    if group is not None:
        return _collective_reserve(size, reserve_gib, group)
    free = available()
    if free < size + reserve_gib * GIB:
        torch.cuda.empty_cache()
        free = available()
        if free < size + reserve_gib * GIB:
            raise MemoryError(
                f"{free / GIB:.2f} GiB available, need {size / GIB:.2f} GiB + {reserve_gib} GiB headroom"
            )


def interleave(scales: torch.Tensor) -> torch.Tensor:
    """SM120 block-scale layout. Every GLM projection is already tile-aligned."""
    m, k = scales.shape
    if m % 128 or k % 4 or scales.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Unexpected scale layout {scales.shape} {scales.dtype}")
    return (
        scales.view(torch.uint8)
        .reshape(m // 128, 4, 32, k // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m, k)
        .view(torch.int32)
    )


class ShardReader:
    def __init__(self, path: str | Path, device="cuda", rank: int | None = None):
        self.path = Path(path)
        self.device = torch.device(device)
        self._slot = 0
        if self.device.type == "cuda":
            self._staging = torch.empty(3, 8 << 20, dtype=torch.uint8, pin_memory=True)
            self._ready = [torch.cuda.Event() for _ in range(3)]
        index = self.path / f"stage{rank}.json"
        if rank is not None and index.is_file():
            mapping = json.loads(index.read_bytes())
        else:
            mapping = json.loads((self.path / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.files = mapping
        self.by_layer = defaultdict(list)
        prefix = PREFIX + "layers."
        for key in mapping:
            if key.startswith(prefix):
                self.by_layer[int(key[len(prefix) :].split(".", 1)[0])].append(key)

    def _copy(self, src, dst=None):
        """Fault in mmap pages on the CPU. Limit pinned staging to three 8 MiB slots.

        A direct GPU read of a cold mapped tensor faults on small page groups on
        GB10. Reuse a slot only after its last asynchronous copy has finished.
        """
        if self.device.type == "cpu":
            return src if dst is None else dst.copy_(src)
        if dst is None:
            dst = torch.empty_like(src, device=self.device)
        if src.dtype != dst.dtype or not (src.is_contiguous() and dst.is_contiguous()):
            raise ValueError("Expected contiguous tensors of matching dtype")
        source = src.view(-1).view(torch.uint8)
        target = dst.view(-1).view(torch.uint8)
        width = self._staging.shape[1]
        for offset in range(0, source.numel(), width):
            k = self._slot % len(self._ready)
            if self._slot >= len(self._ready):
                self._ready[k].synchronize()
            block = source[offset : offset + width]
            host = self._staging[k, : block.numel()]
            host.copy_(block)
            target[offset : offset + width].copy_(host, non_blocking=True)
            self._ready[k].record()
            self._slot += 1
        return dst

    def sync(self) -> None:
        """Wait for all asynchronous H2D copies out of pinned staging before releasing this reader."""
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def get(self, name, *, device=None):
        with safe_open(self.path / self.files[name], framework="pt", device="cpu") as sf:
            value = sf.get_tensor(name)
            if device is not None and torch.device(device) != self.device:
                return value.to(device)
            out = self._copy(value)
            self.sync()
            return out

    def _read(self, names, visit):
        """Consume mapped CPU tensors in file order and let the OS reclaim read pages."""
        groups = defaultdict(list)
        for name in names:
            groups[self.files[name]].append(name)
        for file, keys in sorted(groups.items()):
            path = self.path / file
            with path.open("rb") as raw:
                (n,) = struct.unpack("<Q", raw.read(8))
                if not 0 < n < 100_000_000:
                    raise ValueError(f"invalid safetensors header size {n} in {path}")
                header = json.loads(raw.read(n))
                keys.sort(key=lambda name: header[name]["data_offsets"][0])
                with safe_open(path, framework="pt", device="cpu") as sf:
                    for name in keys:
                        visit(name, sf.get_tensor(name))
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                    os.posix_fadvise(raw.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def layer(self, i):
        """All the layer's parameters except packed experts, relative to the layer prefix."""
        prefix = f"{PREFIX}layers.{i}."
        names = [k for k in self.by_layer[i] if not k.startswith(prefix + "mlp.experts.")]
        if not names:
            raise KeyError(f"No weights for layer {i}")
        params = {}

        def add(name, value):
            params[name[len(prefix) :]] = self._copy(value)

        self._read(names, add)
        return params

    def load_routed(self, i):
        from hibana.v1.models.glm54.target.moe import Routed

        prefix = f"{PREFIX}layers.{i}.mlp.experts."
        names = [k for k in self.by_layer[i] if k.startswith(prefix)]
        e, h, width = 256, 6144, 2048
        if len(names) != e * 3 * 4:
            raise ValueError(f"layer {i} has {len(names)} packed tensors")
        if self.device.type == "cuda":
            require_memory(5184 << 20)
        w13 = torch.empty((e, width * 2, h // 2), dtype=torch.uint8, device=self.device)
        w2 = torch.empty((e, h, width // 2), dtype=torch.uint8, device=self.device)
        s13 = torch.empty((e, width * 2, h // 64), dtype=torch.int32, device=self.device)
        s2 = torch.empty((e, h, width // 64), dtype=torch.int32, device=self.device)
        projections = {
            "up_proj": (w13[:, :width], s13[:, :width], 0),
            "gate_proj": (w13[:, width:], s13[:, width:], 1),
            "down_proj": (w2, s2, 2),
        }
        scalar = torch.full((2, 3, e), float("nan"), dtype=torch.float32)

        def copy(name, value):
            num, proj, kind = name[len(prefix) :].split(".")
            idx = int(num)
            weight, scale, slot = projections[proj]
            if kind == "weight":
                if value.dtype != torch.uint8 or value.shape != weight[idx].shape:
                    raise ValueError(f"Unexpected NVFP4 payload {name}, {value.shape} {value.dtype}")
                self._copy(value, weight[idx])
            elif kind == "weight_scale":
                tile = interleave(self._copy(value))
                if tile.shape != scale[idx].shape:
                    raise ValueError(f"Unexpected NVFP4 scale {name}, {tile.shape}")
                scale[idx].copy_(tile)
            elif kind in ("weight_scale_2", "input_scale"):
                scalar[int(kind == "input_scale"), slot, idx] = value.reshape(())
            else:
                raise ValueError(f"Unexpected NVFP4 parameter {name}")

        self._read(names, copy)
        if not torch.isfinite(scalar).all() or not (scalar > 0).all():
            raise ValueError(f"layer {i} has invalid global scales")
        if not torch.equal(scalar[0, 0], scalar[0, 1]):
            raise ValueError(f"layer {i} has incompatible up and gate global scales")
        glob, act = scalar.unbind(0)
        in13, in2 = act[:2].amax(), act[2].amax()
        params = tuple(
            t.to(self.device) for t in (glob[0] * in13, glob[2] * in2, in13.reciprocal(), in2.reciprocal())
        )
        return Routed(w13, s13, w2, s2, *params)
