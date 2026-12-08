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
