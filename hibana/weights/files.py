"""Whole weight files read once, on worker threads ahead of their use, and the safetensors tensors in them as views.

A load on the GB10 is bound by reading and hashing: cold NVMe reads reach about 1.8 GB/s from one thread and 3.2 GB/s
from several, SHA-256 about 2.2 GB/s a thread, and copying a file-backed mapping to the GPU page-faults it in at a few
hundred MB/s. So a file is read with `readinto` into ordinary memory, hashed there when it has a recorded checksum,
and its tensors are views of that buffer (on the CPU, or of one copy of the whole file on the GPU). `ahead` starts a
read on the pool; `take` returns it, reading on the spot when nothing started it; a `Window` keeps reads started in
the order they will be taken, a bounded number of bytes ahead. (Dropping a file's pages from the page cache once read
left about 4 GiB less MemAvailable after a Flash-Next load, so fewer KV pages: they stay.)

The read and the hash release the GIL, so the pool's workers run beside the main thread's Python. The buffer is an
anonymous mapping (`_buffer`) for the same reason: `bytearray(size)` zero-fills itself holding the GIL (0.35 s/GB on
the GB10), which stalled a main thread for about half of a two-worker read.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import threading
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch

WORKERS = 4
CHUNK = 64 << 20

_DTYPES = {"BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "U16": torch.uint16, "I16": torch.int16,
           "U32": torch.uint32, "I32": torch.int32, "U64": torch.uint64, "I64": torch.int64, "F16": torch.float16,
           "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64, "F8_E4M3": torch.float8_e4m3fn,
           "F8_E5M2": torch.float8_e5m2}

_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_pending: dict[Path, Future] = {}


def _buffer(size: int) -> memoryview:
    """`size` writable bytes for a read: a private anonymous mapping, whose pages the kernel zeroes as `readinto` first
    writes them, without the GIL. Unmapped when the last reference goes (its tensors' too: `as_tensor`)."""
    return memoryview(mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE) if size else bytearray())


def read(path: Path, sha256: str | None = None) -> memoryview:
    """The file's bytes (compares equal to its `bytes`); with `sha256`, checked against it."""
    size = os.path.getsize(path)
    data = _buffer(size)
    with open(path, "rb", buffering=0) as handle:
        done = 0
        while done < size:
            got = handle.readinto(data[done:done + CHUNK])
            if not got:
                raise EOFError(f"{path}: {done} of {size} bytes")
            done += got
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"checksum mismatch for {path}")
    return data


def ahead(path: Path, sha256: str | None = None) -> None:
    """Start reading `path` on the pool (a no-op when it is already read or being read)."""
    global _pool
    path = Path(path)
    with _lock:
        if path not in _pending:
            if _pool is None:
                _pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="hibana-read")
            _pending[path] = _pool.submit(read, path, sha256)


def take(path: Path, sha256: str | None = None) -> memoryview:
    """`path`'s bytes: the read `ahead` started, else one now. A read started ahead with a checksum was checked."""
    with _lock:
        future = _pending.pop(Path(path), None)
    return future.result() if future is not None else read(Path(path), sha256)


def ready(path: Path) -> bool:
    """Whether a read `ahead` started for `path` has finished."""
    with _lock:
        future = _pending.get(Path(path))
    return future is not None and future.done()


def forget(path: Path) -> None:
    """Forget the read `ahead` started for `path` and not taken: cancelled if it has not begun (a running one finishes
    and its buffer goes with its future)."""
    with _lock:
        future = _pending.pop(Path(path), None)
    if future is not None:
        future.cancel()


class Window:
    """Reads of whole files in the order they will be taken (`plan`: path and checksum, or None), started on the pool
    as far ahead as `cap` bytes allow.

    A file counts its whole size from the start of its read until the `take` after its own, so the file in use counts
    too and the reads in flight never hold more than `cap` bytes; a file larger than `cap` starts only when nothing else
    counts. `take` returns each file's bytes as `read` does, checked against its checksum. A file the plan does not hold
    is read on the spot, and planned files a take passes over are forgotten (`skipped`); `close` forgets what is left.
    One thread (the loader's) uses it."""

    def __init__(self, plan: Iterable[tuple[Path, str | None]], cap: int):
        self.cap = int(cap)
        self._plan = deque((Path(p), digest, os.path.getsize(p)) for p, digest in plan)  # not taken yet, in order
        self._started = 0  # how many of the first in `_plan` have their reads started
        self._last = 0  # the size of the file taken last, counted until the next take
        self.bytes = 0  # counted now: started and not taken, and the file taken last
        self.peak = 0
        self.taken = self.ready = self.skipped = self.unplanned = 0  # takes; of them already read; passed over; not planned

    def _count(self, size: int) -> None:
        self.bytes += size
        self.peak = max(self.peak, self.bytes)

    def fill(self) -> None:
        """Start reads, in plan order, while they fit under the cap."""
        while self._started < len(self._plan):
            path, digest, size = self._plan[self._started]
            if self.bytes and self.bytes + size > self.cap:
                return
            ahead(path, digest)
            self._started += 1
            self._count(size)

    def take(self, path: Path, sha256: str | None = None) -> memoryview:
        """`path`'s bytes, checked against `sha256` (as `files.take`); the reads further ahead start first."""
        path = Path(path)
        self.bytes -= self._last  # the caller is done with the file it took last
        self._last = 0
        self.taken += 1
        at = next((i for i, (p, _, _) in enumerate(self._plan) if p == path), None)
        if at is None:
            self.unplanned += 1
            self.fill()
            return take(path, sha256)
        for _ in range(at):  # planned before `path` and never taken: dropped
            p, _, size = self._plan.popleft()
            if self._started:
                self._started -= 1
                self.bytes -= size
                forget(p)
            self.skipped += 1
        _, digest, size = self._plan.popleft()
        if self._started:  # its read started: it stays counted, now as the file in use
            self._started -= 1
            if sha256 is not None and digest != sha256:  # started against another checksum: read and check again
                forget(path)
        else:  # nothing is started: read on the spot below, counted from now
            self._count(size)
        self._last = size
        if ready(path):
            self.ready += 1
        self.fill()
        return take(path, sha256)

    def close(self) -> None:
        """Forget the reads started and not taken; plan nothing more."""
        for i, (path, _, _) in enumerate(self._plan):
            if i < self._started:
                forget(path)
        self.skipped += len(self._plan)
        self._plan.clear()
        self._started = self._last = self.bytes = 0


def layout(data: memoryview) -> dict[str, tuple[torch.dtype, tuple[int, ...], int, int]]:
    """A safetensors file's tensors: name -> (dtype, shape, first byte, end byte) within the file."""
    n = int.from_bytes(data[:8], "little")
    header = json.loads(bytes(data[8:8 + n]))
    header.pop("__metadata__", None)
    base = 8 + n
    return {name: (_DTYPES[t["dtype"]], tuple(t["shape"]), base + t["data_offsets"][0], base + t["data_offsets"][1])
            for name, t in header.items()}


def tensor(raw: torch.Tensor, entry: tuple[torch.dtype, tuple[int, ...], int, int]) -> torch.Tensor:
    """One tensor of a file as a view of `raw`, the whole file as uint8 on any device."""
    dtype, shape, start, end = entry
    return raw[start:end].view(dtype).reshape(shape)


def as_tensor(data: memoryview) -> torch.Tensor:
    """The bytes as a uint8 CPU tensor sharing their memory."""
    return torch.frombuffer(data, dtype=torch.uint8) if len(data) else torch.empty(0, dtype=torch.uint8)


def discard() -> None:
    """Forget every read started ahead and not taken (after a load that failed part way)."""
    with _lock:
        futures = list(_pending.values())
        _pending.clear()
    for future in futures:
        future.cancel()
