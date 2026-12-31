"""Reuse immutable sparse positions across adjacent layers of one TP4 prompt group."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_ACTIVE = ContextVar("glm54_prefill_maps", default=None)


@contextmanager
def group_maps():
    # A new indexer produces a new tensor for every tile. Retain just the
    # last selection for each position, even within the recurrent loop.
    # Standalone kernels and other groups never see this state.
    enabled = os.environ.get("GLM54_PREFILL_MAPS", "0")
    if enabled not in ("0", "1"):
        raise ValueError("Expected GLM54_PREFILL_MAPS=0 or 1")
    token = _ACTIVE.set({} if enabled == "1" else None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def build(indices, start, keys, values):
    packed, counts = keys.prepare(indices, start)
    gather = None if values is None else values.prepare(indices, counts, start)
    return packed, counts, gather


def prepare(indices, start, keys, values):
    """Selectors are immutable inside group_maps, even when the KV bank changes."""
    active = _ACTIVE.get()
    if active is not None:
        stream = torch.cuda.current_stream(indices.device).cuda_stream
        old = active.get(start)
        # Retain the actual selection, since a raw pointer can be recycled.
        # A stream change must rebuild locally or explicitly wait on the
        # original producer. The latter would serialize attention streams.
        if old and old[0] is indices and old[1] == stream and old[2] is values:
            return old[3]
    result = build(indices, start, keys, values)
    if active is not None:
        active[start] = indices, stream, values, result
    return result
