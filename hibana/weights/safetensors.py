"""Read tensors from the pinned snapshot's safetensors shards."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from hibana.weights import files


def _index_name(snap: Path) -> str:
    return "model.safetensors.index.json" if (snap / "model.safetensors.index.json").is_file() else "consolidated.safetensors.index.json"


def _config_name(snap: Path) -> str:
    return "config.json" if (snap / "config.json").is_file() else "params.json"


def snapshot_identity(snap: Path) -> str:
    """The files a model reads from its snapshot (config/params, the index and every shard it names)."""
    idx_name = _index_name(snap)
    cfg_name = _config_name(snap)
    index = json.loads((snap / idx_name).read_text())
    h = hashlib.sha256()
    for name in (cfg_name, idx_name, *sorted(set(index["weight_map"].values()))):
        st = (snap / name).stat()
        h.update(f"{name}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


class SnapshotWeights:
    def __init__(self, snap: Path):
        self.snap = snap
        index = json.loads((snap / _index_name(snap)).read_text())
        self._map: dict[str, str] = index["weight_map"]
        self._fds: dict[str, int] = {}
        self._layouts: dict[str, dict] = {}

    def names(self) -> list[str]:
        return sorted(self._map)

    def __contains__(self, name: str) -> bool:
        return name in self._map

    def _shard(self, shard: str) -> tuple[int, dict]:
        fd = self._fds.get(shard)
        if fd is None:
            fd = os.open(self.snap / shard, os.O_RDONLY)
            self._fds[shard] = fd
            head = os.pread(fd, 8, 0)
            n = int.from_bytes(head, "little")
            self._layouts[shard] = files.layout(bytearray(os.pread(fd, 8 + n, 0)))
        return fd, self._layouts[shard]

    def get(self, name: str) -> torch.Tensor:
        # A ranged read into ordinary memory: the safetensors mapping faults
        # pages in at a few hundred MB/s on GB10 (105 s of a 108 s load),
        # while pread reaches NVMe speed and the device copy then stages at
        # 3 GB/s.
        shard = self._map[name]
        fd, layout = self._shard(shard)
        dtype, shape, start, end = layout[name]
        if end == start:
            return torch.empty(shape, dtype=dtype)
        data = bytearray(end - start)
        view = memoryview(data)
        done = 0
        while done < len(data):
            got = os.preadv(fd, [view[done:]], start + done)
            if not got:
                raise EOFError(f"{shard}: {name} at {done} of {len(data)} bytes")
            done += got
        return torch.frombuffer(data, dtype=torch.uint8).view(dtype).reshape(shape)

    def shards(self, names) -> list[Path]:
        """The files holding `names`, in first-use order."""
        return [self.snap / shard for shard in dict.fromkeys(self._map[name] for name in names)]

    def ahead(self, names) -> None:
        """Start reading the files holding `names` whole (`files.ahead`), for a later `get_whole`."""
        for path in self.shards(names):
            files.ahead(path)

    def get_whole(self, names, device) -> dict[str, torch.Tensor]:
        """`names` as views of one device copy of each file holding them, read whole (`weights/files.py`): for files
        that hold little else, such as one layer's routed experts. The files' other tensors are copied too."""
        out = {}
        for path in self.shards(names):
            data = files.take(path)
            entries = files.layout(data)
            raw = files.as_tensor(data).to(device)
            del data
            out.update({name: files.tensor(raw, entries[name]) for name in names if self.snap / self._map[name] == path})
        return out

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._layouts.clear()
