"""Reads single tensors from the checkpoint's consolidated shards."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from hibana.weights import files
from hibana.weights.mistral import drop_page_cache


class Weights:
    def __init__(self, snap: Path):
        self.snap = Path(snap)
        self._shards: dict[str, str] = json.loads((self.snap / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self._open: dict[str, tuple[int, dict]] = {}

    def _shard(self, name: str) -> tuple[int, dict]:
        shard = self._shards[name]
        if shard not in self._open:
            fd = os.open(self.snap / shard, os.O_RDONLY)
            header = 8 + int.from_bytes(os.pread(fd, 8, 0), "little")
            self._open[shard] = fd, files.layout(memoryview(bytearray(os.pread(fd, header, 0))))
        return self._open[shard]

    def get(self, name: str) -> torch.Tensor:
        """The tensor on the CPU, by a ranged read: a mapping faults its pages in at a fraction of the drive's speed."""
        fd, layout = self._shard(name)
        dtype, shape, start, end = layout[name]
        data = bytearray(end - start)
        view, done = memoryview(data), 0
        while done < len(data):
            got = os.preadv(fd, [view[done:]], start + done)
            if not got:
                raise EOFError(f"{name}: {done} of {len(data)} bytes")
            done += got
        return torch.frombuffer(data, dtype=torch.uint8).view(dtype).reshape(shape)

    def close(self) -> None:
        """Close the shards and drop them from the page cache, which shares its memory with the GPU."""
        for fd, _ in self._open.values():
            os.close(fd)
        for shard in self._open:
            drop_page_cache(self.snap / shard)
        self._open.clear()
