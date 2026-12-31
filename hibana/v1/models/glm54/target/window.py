"""Second-cycle GLM KV storage and rollback for a 128-position causal window."""

from __future__ import annotations

import os

import torch

from hibana.v1.models.glm54.target.replay import Position

HISTORY = 127
RING_SLOTS = 1024
MAX_CHUNK = RING_SLOTS - HISTORY


def allocate_current(prefix: torch.Tensor) -> torch.Tensor:
    """Allocate a full or circular current bank. The prefix always stays full."""
    mode = os.environ.get("GLM54_WINDOW", "full")
    if mode not in ("full", "ring"):
        raise ValueError("Expected GLM54_WINDOW=full or ring")
    return torch.empty_like(prefix[:RING_SLOTS] if mode == "ring" else prefix)


def write_current(bank: torch.Tensor, kv: torch.Tensor, start: Position | int) -> None:
    """Write all new rows without clobbering the first query's lookback.

    A Position carries device indices. Its fixed limit bounds the span on
    every graph replay, so no host read of the cursor is needed.
    """
    slots, rows = len(bank), len(kv)
    if isinstance(start, Position):
        positions = start.positions
        if start.limit > slots:
            if rows + HISTORY > slots:
                raise ValueError("Current KV block would overwrite sliding-window history")
            positions = positions.remainder(slots)
        bank.index_copy_(0, positions, kv)
        return
    if start < 0 or rows + min(start, HISTORY) > slots:
        raise ValueError("Invalid current KV span or insufficient sliding-window history")
    if not rows:
        return
    slot = start % slots
    first = min(slots - slot, rows)
    bank[slot : slot + first].copy_(kv[:first])
    if first < rows:
        bank[: rows - first].copy_(kv[first:])


def current_tail(bank: torch.Tensor, n: int) -> torch.Tensor:
    """Chronological [max(0, n-127), n). A nonwrapping result aliases the bank."""
    count = min(n, HISTORY)
    if not 0 <= count <= len(bank):
        raise ValueError("Incomplete current KV history")
    if not count:
        return bank[:0]
    first = (n - count) % len(bank)
    end = first + count
    if end <= len(bank):
        return bank[first:end]
    return torch.cat((bank[first:], bank[: end - len(bank)]))


def snapshot_windows(model, n: int) -> dict:
    """Preserve the prompt tail only on ranks whose current banks can wrap."""
    state = {}
    layers = getattr(model, "layers", None)
    if not layers or not n:
        return state
    blocks = layers.items() if hasattr(layers, "items") else enumerate(layers)
    for i, block in blocks:
        attn = getattr(block, "attn", None)
        bank = getattr(attn, "current", None)
        if bank is None:
            continue
        prefix = getattr(attn, "prefix", None)
        capacity = len(prefix) if prefix is not None else getattr(model, "capacity", len(bank))
        if len(bank) < capacity:
            tail = current_tail(bank, n)
            state[i] = (n - len(tail), tail.clone())
    return state


def restore_windows(model, state) -> None:
    """Restore before rerunning the final prompt token, even after many wraps."""
    if state:
        for i, (start, tail) in state.items():
            write_current(model.layers[i].attn.current, tail, start)
