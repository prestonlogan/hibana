"""Bounded read-ahead for the packed matrices in one TP4 expert group.

Disk workers fill raw CPU buffers. The calling thread owns CUDA copies and
consumes entries in the same order as the original four-way gathers.
"""

from __future__ import annotations

import errno
import json
import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass

import torch

_SLOTS = 4
_SLAB = 24 << 20
STAGING_BYTES = _SLOTS * _SLAB
_ALIGN = 4096
_UNSUPPORTED = {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}


def enabled():
    value = os.environ.get("GLM54_READ_AHEAD", "0")
    if value not in ("0", "1", "direct"):
        raise ValueError("Expected GLM54_READ_AHEAD=0, 1 or direct")
    return value != "0"


@dataclass(frozen=True, slots=True)
class Matrix:
    name: str
    expert: int
    projection: str
    scale: bool
    shape: tuple[int, int]

    @property
    def dtype(self):
        return torch.float8_e4m3fn if self.scale else torch.uint8


def matrices(prefix):
    """One shared transfer schedule, including ranks with no local source."""
    for field in ("weight", "weight_scale"):
        scale = field == "weight_scale"
        for expert in sorted(range(256), key=str):
            for projection in ("down_proj", "gate_proj", "up_proj"):
                h, w = (6144, 2048) if projection == "down_proj" else (2048, 6144)
                name = f"{prefix}{expert}.{projection}.{field}"
                yield Matrix(name, expert, projection, scale, (h, w // (16 if scale else 2)))


@dataclass(slots=True)
class _Batch:
    fd: int
    offset: int
    size: int
    entries: list[Matrix]
    direct_fd: int | None = None


def _open_direct(file, resources):
    """Use a second descriptor for the aligned bulk reads. Keep headers buffered."""
    if not hasattr(os, "O_DIRECT"):
        warnings.warn("Direct I/O unavailable, falling back to buffered reads", RuntimeWarning)
        return None
    try:
        fd = os.open(file.name, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED:
            raise
        warnings.warn("Filesystem does not support direct I/O, using buffered reads", RuntimeWarning)
        return None
    resources.callback(os.close, fd)
    if not os.path.samestat(os.fstat(file.fileno()), os.fstat(fd)):
        raise OSError(f"Checkpoint changed while opening {file.name}")
    return fd


def _plan(reader, entries, resources, *, direct=False):
    """Coalesce adjacent ranges only. Validate all offsets before scheduling I/O."""
    opened = {}
    batches = []
    # Allow alignment of the destination address and both ends of the
    # file range without changing the existing pinned memory budget.
    limit = _SLAB - 3 * _ALIGN if direct else _SLAB
    for item in entries:
        name = reader.files[item.name]
        if name not in opened:
            file = resources.enter_context((reader.path / name).open("rb"))
            length = os.fstat(file.fileno()).st_size
            size = int.from_bytes(file.read(8), "little")
            if not 0 < size < 100_000_000 or 8 + size > length:
                raise ValueError(f"Invalid safetensors header in {name}")
            fd2 = _open_direct(file, resources) if direct else None
            opened[name] = file.fileno(), length, 8 + size, json.loads(file.read(size)), fd2
        fd, length, base, header, fd2 = opened[name]
        meta = header[item.name]
        start, stop = meta["data_offsets"]
        # Both the packed U8 weights and the E4M3 scales use one byte per element.
        count = math.prod(item.shape)
        if (
            meta["dtype"] != ("F8_E4M3" if item.scale else "U8")
            or meta["shape"] != list(item.shape)
            or type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= length - base
            or stop - start != count
            or count > limit
        ):
            raise ValueError(f"Invalid packed matrix {item.name} in {name}")
        offset = base + start
        prev = batches[-1] if batches else None
        if prev is None or prev.fd != fd or prev.offset + prev.size != offset or prev.size + count > limit:
            batches.append(_Batch(fd, offset, count, [item], fd2))
        else:
            prev.size += count
            prev.entries.append(item)
    return batches


def _read(batch, target):
    if len(target) < batch.size:
        raise ValueError("Checkpoint slab too small")
    if batch.direct_fd is not None:
        lead = batch.offset % _ALIGN
        needed = lead + batch.size
        total = (needed + _ALIGN - 1) // _ALIGN * _ALIGN
        if total <= len(target):
            try:
                got = os.preadv(batch.direct_fd, [target[:total]], batch.offset - lead)
            except OSError as exc:
                if exc.errno not in _UNSUPPORTED:
                    raise
                warnings.warn("Direct I/O failed alignment checks, using buffered reads", RuntimeWarning)
            else:
                # A short final sector at EOF is valid if the payload is
                # complete. Retry the exact range buffered on other short reads.
                if got >= needed:
                    return lead
    pos = 0
    while pos < batch.size:
        n = os.preadv(batch.fd, [target[pos : batch.size]], batch.offset + pos)
        if not n:
            raise EOFError(f"Short checkpoint read near {batch.entries[0].name}")
        pos += n
    return 0


def _pipeline(batches, host, device, events):
    # Three queued reads leave the fourth slot available for the preceding
    # GPU copy. Both memoryviews and tensors refer to the same host allocation.
    slots = len(host)
    views = [memoryview(row.numpy()) for row in host]
    pending = {}
    with ExitStack() as cleanup:
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="glm54-reader")
        cleanup.callback(pool.shutdown, wait=True, cancel_futures=True)

        def queue(i):
            slot = i % slots
            if i >= slots and events:
                events[slot].synchronize()
            pending[i] = pool.submit(_read, batches[i], views[slot])

        for i in range(min(slots - 1, len(batches))):
            queue(i)
        for i, batch in enumerate(batches):
            slot = i % slots
            offset = pending.pop(i).result()
            for j, item in enumerate(batch.entries):
                end = offset + math.prod(item.shape)
                # Match ShardReader._copy's byte transfers, including FP8 bit
                # patterns. Only reinterpret bytes after the copy.
                raw = host[slot, offset:end].to(device, copy=True, non_blocking=True)
                if events:
                    # Fence every copy before handing it to the collective.
                    # Even an exception midway through a slab leaves a fence
                    # for the last submitted DMA on the loader's CUDA stream.
                    events[slot].record()
                    if i < slots and j == 0:
                        cleanup.callback(events[slot].synchronize)
                yield item, raw.view(item.dtype).view(item.shape)
                del raw
                offset = end
            if i + slots - 1 < len(batches):
                queue(i + slots - 1)


def sources(reader, files, prefix, ahead):
    """Yield one matrix at a time. Close this generator if consumption stops early."""
    entries = matrices(prefix)
    if ahead and files:
        with ExitStack() as resources:
            direct = os.environ.get("GLM54_READ_AHEAD") == "direct"
            batches = _plan(reader, entries, resources, direct=direct)
            cuda = reader.device.type == "cuda"
            host = torch.empty((_SLOTS, _SLAB), dtype=torch.uint8, device="cpu", pin_memory=cuda)
            if direct:
                host = host[:, (-host.data_ptr()) % _ALIGN :]
            events = [torch.cuda.Event() for _ in range(_SLOTS)] if cuda else None
            yield from _pipeline(batches, host, reader.device, events)
        return

    for item in entries:
        if files:
            value = files[reader.files[item.name]].get_tensor(item.name)
            source = reader._copy(value)
        else:
            source = torch.empty(item.shape, dtype=item.dtype, device=reader.device)
        yield item, source
        del source
