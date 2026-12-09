# SPDX-License-Identifier: Apache-2.0
"""The accept step's per-slot window commit in one launch (HIBANA_COMMIT_FUSED=1).

For each batch row b with counts[b] > 0, copy the verify window at its last accepted step into the row's slot:
dst[l, slots[b]] = src[l, b, counts[b] - 1] for every layer l. Rows with count 0 (padded rows, which share the dummy
slot) write nothing; the torch reference writes the slot's own contents back, so the result is identical. A pure copy:
bitwise the gather / where / index_put sequence it replaces (four generic index kernels per tensor).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _commit(src, dst, slots, counts, B: tl.constexpr, S: tl.constexpr, R: tl.constexpr,
            SRC_LAYER, DST_LAYER, BLOCK: tl.constexpr):
    lb, chunk = tl.program_id(0), tl.program_id(1)
    layer, row = (lb // B).to(tl.int64), lb % B
    count = tl.load(counts + row)
    if count > 0:
        slot = tl.load(slots + row).to(tl.int64)
        offs = chunk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < R
        x = tl.load(src + layer * SRC_LAYER + (row * S + count - 1).to(tl.int64) * R + offs, mask)
        tl.store(dst + layer * DST_LAYER + slot * R + offs, x, mask)


def supported(src: torch.Tensor, dst: torch.Tensor, layered: bool) -> bool:
    lead = 3 if layered else 2
    return (src.is_cuda and src.dtype == dst.dtype and src.is_contiguous() and dst.is_contiguous()
            and src.shape[lead:] == dst.shape[lead - 1:] and (not layered or src.shape[0] == dst.shape[0]))


def commit(src: torch.Tensor, dst: torch.Tensor, slots: torch.Tensor, counts: torch.Tensor, layered: bool = True) -> None:
    """src [L, n, S, *R] (or [n, S, *R] with layered=False), dst [L, total, *R] (or [total, *R]); slots, counts [b]
    on the device (the first b rows of src are the batch)."""
    if not layered:
        src, dst = src.unsqueeze(0), dst.unsqueeze(0)
    layers, n, steps = src.shape[:3]
    r = src[0, 0, 0].numel()
    b = counts.numel()
    block = min(4096, triton.next_power_of_2(r))
    _commit[(layers * b, triton.cdiv(r, block))](src, dst, slots, counts, b, steps, r, src.stride(0), dst.stride(0),
                                                 block, num_warps=4)


def reference(src, dst, slots, counts, layered: bool = True) -> None:
    """The torch sequence `AcceptGraphs._writes_body` runs without the flag."""
    b = counts.numel()
    rows = torch.arange(b, device=src.device)
    live, last, at = counts > 0, (counts - 1).clamp(min=0), slots.long()
    if layered:
        w = src[:, rows, last]
        dst[:, at] = torch.where(live.view(1, b, *[1] * (w.dim() - 2)), w, dst[:, at])
    else:
        w = src[rows, last]
        dst[at] = torch.where(live.view(b, *[1] * (w.dim() - 1)), w, dst[at])


@triton.jit
def _feedback_rows(starts, ring_slots, counts, positions, rows, pages, B, S: tl.constexpr, WINDOW, PITCH,
                   S_STARTS, S_SLOTS, S_COUNTS, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    mask = i < B * S
    b, off = i // S, i % S
    start = tl.load(starts + b * S_STARTS, mask, 0).to(tl.int64)  # strided: the accept graph passes meta[:, 1] / [:, 2]
    count = tl.load(counts + b * S_COUNTS, mask, 0).to(tl.int64)
    ring_slot = tl.load(ring_slots + b * S_SLOTS, mask, 0).to(tl.int64)
    pos = start + off
    slot = tl.where(off < count, ring_slot, 0)
    ring = pos % WINDOW
    ring = tl.where(ring < 0, ring + WINDOW, ring)  # torch's floor mod: a start of -1 (dummy rows) wraps to the ring's end
    tl.store(positions + i, pos, mask)
    tl.store(rows + i, slot * WINDOW + ring, mask)
    tl.store(pages + i, slot * PITCH + ring, mask)


def feedback_rows(starts, ring_slots, counts, steps: int, window: int, pitch: int):
    """HIBANA_FEEDBACK_ROWS_FUSED=1: the proposer feedback's positions, ring rows and cache rows [b * steps] int64 in one
    launch (the integer arithmetic of `ParallelProposer.feedback_device`'s torch sequence, floor mod for negative starts)."""
    b = starts.shape[0]
    out = torch.empty((3, b * steps), dtype=torch.int64, device=starts.device)
    _feedback_rows[(1,)](starts, ring_slots, counts, out[0], out[1], out[2], b, steps, window, pitch,
                         starts.stride(0), ring_slots.stride(0), counts.stride(0), triton.next_power_of_2(b * steps), num_warps=1)
    return out[0], out[1], out[2]
