"""Overlap prefill transfers and computation across independent, chronological TP4 tiles."""

from __future__ import annotations

import os
from collections import deque
from contextlib import nullcontext
from functools import lru_cache

import torch

from hibana.v1.models.glm54.target import attention, fabric
from hibana.v1.models.glm54.target.attention import LATENT, ROPE, TOPK, rmsnorm
from hibana.v1.models.glm54.target.kernels.prefill_bf16 import reduction as mlp_reduction
from hibana.v1.models.glm54.target.layer import router
from hibana.v1.models.glm54.target.layout import LOOP_END
from hibana.v1.models.glm54.target.redistribute import PROJECTION_RANK


class Queue:
    """One stream serializes both the native prefill channel and Hibana.

    A collective waits for its producer and exposes an event for its first
    consumer. The host submits all transfers from the main compute stream,
    including reductions whose input came from the side stream.
    Every layer rejoins main before calling a collective outside this queue.
    """

    def __init__(self):
        self.comm = torch.cuda.Stream(priority=-1)
        self.pending = deque()

    def begin(self):
        # Cross-stream buffers need a real completion event before the CUDA
        # allocator can reuse them. Keep at most two groups in flight.
        if len(self.pending) >= 2:
            self.pending.popleft().synchronize()

    def end(self):
        self.pending.append(torch.cuda.current_stream().record_event())

    def throttle(self):
        self.end()
        self.begin()

    def send(self, fn, x, *args, producer=None):
        stream = torch.cuda.current_stream()
        self.comm.wait_stream(stream if producer is None else producer)
        x.record_stream(self.comm)
        with torch.cuda.stream(self.comm):
            value = fn(x, *args)
            done = self.comm.record_event()
        value.record_stream(stream)
        return value, done

    def receive(self, handle):
        value, ready = handle
        torch.cuda.current_stream().wait_event(ready)
        return value


@lru_cache(maxsize=1)
def _queue():
    # TP4 uses one fixed CUDA device per process.
    return Queue()


@lru_cache(maxsize=1)
def _attention_stream():
    return torch.cuda.Stream()


def _partial_stream(layer, tiles, cycle):
    mode = os.environ.get("GLM54_PREFILL_ATTN_STREAM", "0")
    if mode not in ("0", "1", "index"):
        raise ValueError("GLM54_PREFILL_ATTN_STREAM must be 0, 1 or index")
    if mode == "0" or layer.i < 3 or not layer.local_router or not tiles[0].is_cuda:
        return None
    if mode == "index" and (cycle or not layer.attn.full):
        return None
    return _attention_stream()


class Lookahead:
    """Only local projections can cross a layer boundary, never a collective."""

    def __init__(self, layers, *, normalize=False):
        self.layers = layers
        self.ready = {}
        self.normalize = normalize
        self.workspace = None

    def following(self, layer, cycle, *, keep_norm=False):
        # A loop gate changes the next input. A first-pass indexer also
        # needs this tile's normalized activation when its turn comes.
        if not layer.attn.primary or layer.i == LOOP_END - 1:
            return None
        nxt = self.layers.get(layer.i + 1)
        if nxt is None or not nxt.overlap or (nxt.attn.full and not cycle and not keep_norm):
            return None
        return nxt

    def prepare(self, layer, tile, pos, normalized=None):
        attn = layer.attn
        rows = slice(pos, pos + len(tile))
        x = normalized if normalized is not None else rmsnorm(tile, layer.pre)
        self.ready[layer.i, pos] = attn.local_qkv(x, attn.cos[rows], attn.sin[rows]), normalized


def _projections(queue, layer, tiles, positions, indices, cycle, lookahead=None):
    attn = layer.attn
    for tile, pos, previous in zip(tiles, positions, indices, strict=True):
        stop = pos + len(tile)
        cos, sin = attn.cos[pos:stop], attn.sin[pos:stop]
        if lookahead is not None and lookahead.ready:
            local, x = lookahead.ready.pop((layer.i, pos))
            if attn.full and not cycle and x is None:
                raise RuntimeError("Unexpected staged QKV for an indexer layer")
        else:
            # On other ranks local_qkv only allocates the receive buffer.
            x = tile if lookahead is not None and not attn.primary else rmsnorm(tile, layer.pre)
            local = attn.local_qkv(x, cos, sin)
        qkv = queue.send(fabric.share, local, PROJECTION_RANK)
        index = None
        if attn.full and not cycle:
            previous = None
            if attn.primary:
                # The primary can start indexing while its broadcast is live.
                keys = attn.indexer.forward(x, local[:, :2048].contiguous(), pos)
            if stop > TOPK:
                # Positions are in [-1, stop), including the causal mask.
                # The grouped kernels widen before byte-address arithmetic.
                compact = attention._PREFILL != "default" and len(tile) == 512 and stop <= 32768
                dtype = torch.int16 if compact else torch.int32
                if attn.primary:
                    keys = keys.to(dtype)
                else:
                    keys = torch.empty(len(tile), TOPK, dtype=dtype, device=x.device)
                index = queue.send(fabric.share, keys, PROJECTION_RANK)
        yield tile, qkv, index, previous, cos, sin, pos


def _partials(queue, layer, tiles, positions, indices, cycle, lookahead):
    attn = layer.attn
    stream = _partial_stream(layer, tiles, cycle)
    origin = {} if stream is None else {"producer": stream}
    work = _projections(queue, layer, tiles, positions, indices, cycle, lookahead)
    for tile, qkv, index, previous, cos, sin, pos in _ahead(work):
        # The QKV transfer follows its producer on main. Wait for its
        # completion here, without waiting for main's later indexer or gate.
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            packet = queue.receive(qkv)
            keys = queue.receive(index) if index is not None else previous
            if stream is not None:
                packet.record_stream(stream)
                if keys is not None:
                    keys.record_stream(stream)
            q, kv = packet.split((2048, LATENT + ROPE), dim=-1)
            # Every write and read, including a short tail, stays on one
            # stream so the current bank cannot wrap ahead of a reader.
            attn.write_kv(kv, pos, cycle)
            partial = attn.partial(q, cos, sin, pos, cycle, keys)
        # Keep the reduction in its original place on the single transfer
        # stream. The gate on main will wait for its completed result.
        yield tile, queue.send(attn.reduce, partial, q.dtype, **origin), keys


def _ahead(stream):
    """Start one more transfer before waiting for the preceding result."""
    iterator = iter(stream)
    first = next(iterator)
    for second in iterator:
        yield first
        first = second
    yield first


def _dense(queue, layer, partials, reduce_mlp):
    # The first three layers have no routed experts. The MLP can follow the
    # preceding attention reduction without waiting for a full layer of rows.
    for x, handle, keys in _ahead(partials):
        residual = x + queue.receive(handle)
        partial = layer.shared(rmsnorm(residual, layer.post), None)
        yield residual, queue.send(reduce_mlp, partial), keys


def _early(joined, tile):
    mode = os.environ.get("GLM54_PREFILL_EARLY", "0")
    if mode not in ("0", "1"):
        raise ValueError("GLM54_PREFILL_EARLY must be 0 or 1")
    return (
        mode == "1"
        and tile == 512
        and 5632 <= len(joined) <= 8192
        and joined.is_cuda
        and not torch.cuda.is_current_stream_capturing()
    )


def _mlp_parts(queue, layer, reduce_mlp, joined, ids, weights, tile):
    ready = 0
    if _early(joined, tile):
        from hibana.v1.models.glm54.target.kernels.moe_prefill import first_bank

        routed, side, ready = first_bank(
            layer.routed, joined, torch.cat(ids), torch.cat(weights), _attention_stream
        )
        if ready:
            # Attention has rejoined main through the gate. The native
            # event orders all inputs and the first down bank before side.
            for tensor in (joined, routed, layer.up, layer.gate, layer.down):
                tensor.record_stream(side)
    else:
        routed = layer.routed(joined, torch.cat(ids), torch.cat(weights))
    for j, (h, y) in enumerate(zip(joined.split(tile), routed.split(tile), strict=True)):
        if (j + 1) * tile <= ready:
            # No wait on the rest of the down projection. Main learns of
            # this read via the matching reduction before reusing h in place.
            with torch.cuda.stream(side):
                partial = layer.shared(h, y)
            yield queue.send(reduce_mlp, partial, producer=side)
            del partial
        else:
            # Includes the tile straddling an unaligned bank boundary.
            yield queue.send(reduce_mlp, layer.shared(h, y))


def overlapped(layer, tiles, positions, indices, cycle, lookahead=None):
    reduce_mlp = mlp_reduction()
    queue = _queue()
    queue.begin()
    residuals, selected, inputs, ids, weights = [], [], [], [], []
    n = len(tiles[0])
    timeline = _partials(queue, layer, tiles, positions, indices, cycle, lookahead)
    if layer.i < 3:
        for residual, handle, keys in _ahead(_dense(queue, layer, timeline, reduce_mlp)):
            residuals.append(residual + queue.receive(handle))
            selected.append(keys)
            if len(residuals) % 4 == 0:
                queue.throttle()
        queue.end()
        return residuals, selected
    if layer.local_router:
        timeline = _ahead(timeline)
    else:
        # A non-replicated router uses the same transport on the compute stream.
        timeline = list(timeline)
        queue.receive(timeline[-1][1])
    fast = getattr(layer, "prefill_router", None) if layer.local_router else None
    if fast is not None and getattr(layer, "packed_only", False):
        fast = fast.expanded()
    fuse = (
        lookahead is not None
        and lookahead.normalize
        and n == 512
        and layer.attn.primary
        and fast is not None
        and fast.active
    )
    if fast is not None:
        # Populate the final contiguous expert input in place. Score the
        # original attention tiles independently, including a short tail.
        # On the projection rank the previous MLP left the next layer's
        # normalized inputs here. Each indexer reads its rows on this same
        # stream before fast.prepare overwrites them with the expert input.
        joined = lookahead.workspace if fuse else None
        shape = (sum(map(len, tiles)), tiles[0].shape[1])
        if joined is None:
            joined = tiles[0].new_empty(shape)
            if fuse:
                lookahead.workspace = joined
        elif joined.shape != shape:
            raise RuntimeError("A lookahead workspace cannot span different prefill groups")
        offset = 0
    for x, handle, keys in timeline:
        if fast is not None:
            dest = joined.narrow(0, offset, len(x))
            residual, experts, scales = fast.prepare(x, queue.receive(handle), dest)
            offset += len(x)
        else:
            residual = x + queue.receive(handle)
            h = rmsnorm(residual, layer.post)
            if layer.local_router:
                experts, scales = router(h, layer.router_weight, layer.bias)
            else:
                experts, scales = layer.routes(h)
            inputs.append(h)
        residuals.append(residual)
        selected.append(keys)
        ids.append(experts)
        weights.append(scales)
        if len(residuals) % 4 == 0:
            queue.throttle()
    if fast is None:
        joined = torch.cat(inputs)
    del inputs, timeline
    parts = _mlp_parts(queue, layer, reduce_mlp, joined, ids, weights, n)
    values = []
    following = lookahead.following(layer, cycle, keep_norm=fuse) if lookahead is not None else None
    for x, y in zip(residuals, _ahead(parts), strict=True):
        # The following tile's sum is already queued. Fill its wait with
        # local work only. The next layer still issues every transfer and
        # cache write in the original order. Bound storage to 31 packets.
        j = len(values)
        stage = following is not None and j < 31 and j + 1 < len(tiles) and len(tiles[j + 1]) == n
        norm = None
        if stage and fuse:
            # Both expert branches have consumed this slice. Only the
            # independent MLP result reached the communication stream.
            norm = joined.narrow(0, j * n, n)
            values.append(fast.add_norm(x, queue.receive(y), following.pre, norm))
        else:
            values.append(x + queue.receive(y))
        if stage:
            lookahead.prepare(following, values[-1], positions[j], norm)
        if len(values) % 4 == 0:
            queue.throttle()
    queue.end()
    return values, selected
