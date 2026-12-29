"""Immutable GDN metadata shared by every layer of one prefill forward.

Sequence lengths stay on the CPU; planning never reads a CUDA tensor. This
plan is independent of ``ForwardContext.batched`` and therefore cannot change
the cold-ragged versus cached-paged attention path. A context owns one plan:
create a new context when its sequence, slot or checkpoint metadata changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from math import gcd
from typing import TYPE_CHECKING

import torch

from hibana.engine.upload import upload

if TYPE_CHECKING:
    from hibana.engine.context import ForwardContext


@dataclass(frozen=True)
class GdnPrefillPlan:
    query_start_loc: torch.Tensor
    cache_indices: torch.Tensor
    has_initial_state: torch.Tensor
    seq_lens: tuple[int, ...]
    chunk_indices: torch.Tensor
    chunk_offsets: torch.Tensor
    # (destination slot, end of pre-conv inputs, entering-chunk state index)
    checkpoints: tuple[tuple[int, int, int], ...]
    cute_cu_seqlens: torch.Tensor
    checkpoint_interval: int
    checkpoint_cu_starts: torch.Tensor
    checkpoint_indices: torch.Tensor
    checkpoint_destinations: torch.Tensor
    checkpoint_count: int
    b12x_ckpt_ok: bool = False
    b12x_cu: torch.Tensor | None = None
    b12x_init: torch.Tensor | None = None
    b12x_fin: torch.Tensor | None = None
    b12x_cp_idx: torch.Tensor | None = None
    b12x_cp_off: torch.Tensor | None = None
    b12x_ns: torch.Tensor | None = None
    b12x_nt: torch.Tensor | None = None
    slot_cpu: int = -1  # state slot of a single-sequence chunk, when known without a GPU read


@dataclass
class GdpSegment:
    """One b12x call of a chunk that holds several checkpoints: rows [start, end), then copy the state to `copy_to`."""
    start: int
    end: int
    slot: int
    copy_to: tuple[int, ...]
    seq_lens: tuple[int, ...]
    b12x_cu: torch.Tensor
    b12x_init: torch.Tensor
    b12x_fin: torch.Tensor
    b12x_cp_idx: torch.Tensor
    b12x_cp_off: torch.Tensor
    b12x_ns: torch.Tensor
    b12x_nt: torch.Tensor


_SEGMENTS: dict[int, tuple[object, list[GdpSegment]]] = {}


def checkpoint_segments(plan: GdnPrefillPlan) -> list[GdpSegment]:
    """Split a single-sequence chunk at every checkpoint. Built once per chunk and shared by all layers."""
    cached = _SEGMENTS.get(0)
    if cached is not None and cached[0] is plan:
        return cached[1]
    slots: dict[int, list[int]] = {}
    for slot, end, _ in plan.checkpoints:
        slots.setdefault(end, []).append(slot)
    total, device, cap = plan.seq_lens[0], plan.b12x_cu.device, plan.b12x_fin.shape[0]
    stops = sorted({*slots, total})
    # One upload for every segment's small integer inputs: cu | init | [tokens].
    table = []
    start = 0
    for end in stops:
        n = end - start
        table += [0] + [n] * cap + ([plan.slot_cpu] + [-1] * (cap - 1)) + [n]
        start = end
    row = 2 * cap + 2
    ints = upload(table, torch.int32, device)
    none, zero = torch.full((cap,), -1, dtype=torch.int32, device=device), torch.zeros(cap, dtype=torch.int32, device=device)
    parts, start = [], 0
    for i, end in enumerate(stops):
        cu, init, nt = ints[i * row:(i + 1) * row].split([cap + 1, cap, 1])
        parts.append(GdpSegment(start, end, plan.slot_cpu, tuple(slots.get(end, ())), (end - start,), cu,
                                plan.b12x_init if i == 0 else init, plan.b12x_fin, none, zero, plan.b12x_ns, nt))
        start = end
    _SEGMENTS[0] = (plan, parts)
    return parts


def prepare_gdn_prefill(ctx: ForwardContext | None, tokens: int, device: torch.device | str) -> GdnPrefillPlan:
    if ctx is not None and ctx.gdn_plan is not None:
        return ctx.gdn_plan
    single_slot = -1
    if ctx is not None and ctx.batched:
        lengths = tuple(ctx.seq_lens)
        prefixes = tuple(ctx.seq_prefix_lens)
        cu, slots = ctx.cu_seqlens, ctx.seq_slots
        checkpoint_seqs = ctx.checkpoint_seqs
        if slots is None or slots.numel() != len(lengths) or cu.numel() != len(lengths) + 1:
            raise ValueError("GDN prefill sequence metadata has inconsistent shapes")
    else:
        lengths = (tokens,)
        prefixes = (ctx.prefix_len if ctx is not None else 0,)
        slot = ctx.slot if ctx is not None and ctx.state_pool is not None else 0
        single_slot = slot
        cu = upload([0, tokens], torch.int32, device)
        slots = upload([slot], torch.int32, device)
        checkpoint_seqs = [0] * (len(ctx.checkpoint_positions) if ctx is not None else 0)
    if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != tokens or len(prefixes) != len(lengths):
        raise ValueError("GDN prefill needs positive CPU sequence lengths covering all tokens")
    starts = (0, *accumulate(lengths))
    offsets = (0, *accumulate((n + 63) // 64 for n in lengths))
    indices = [(i, c) for i, n in enumerate(lengths) for c in range((n + 63) // 64)]
    checkpoints = []
    checkpoint_local = []
    if ctx is not None:
        if len(ctx.checkpoint_positions) != len(ctx.checkpoint_slots) or len(checkpoint_seqs) != len(ctx.checkpoint_slots):
            raise ValueError("GDN prefill checkpoint metadata has inconsistent lengths")
        for pos, slot, i in zip(ctx.checkpoint_positions, ctx.checkpoint_slots, checkpoint_seqs):
            local = pos - prefixes[i]
            if local % 64 or not 0 < local < lengths[i]:
                raise ValueError("GDN checkpoint must be an interior 64-token boundary")
            checkpoints.append((slot, starts[i] + local, offsets[i] + local // 64))
            checkpoint_local.append((i, local))
    # CuTe snapshots the state AFTER each interval, unlike FLA's entering-chunk
    # history. Use the largest interval covering every requested boundary;
    # ordinary serving checkpoints therefore do not need a full 64-token history.
    interval = 0
    for _, local in checkpoint_local:
        interval = gcd(interval, local)
    checkpoint_starts = (0, *accumulate(n // interval for n in lengths)) if interval else (0,) * (len(lengths) + 1)
    unique_checkpoints = sorted(set(checkpoint_local))
    packed_indices = {boundary: j for j, boundary in enumerate(unique_checkpoints)}
    checkpoint_indices = [packed_indices[boundary] for boundary in checkpoint_local]
    lookup = [-1] * checkpoint_starts[-1]
    for (i, local), j in packed_indices.items():
        lookup[checkpoint_starts[i] + local // interval - 1] = j
    num_seqs = len(lengths)
    cp_slots_cpu = [-1] * num_seqs
    cp_offs_cpu = [0] * num_seqs
    b12x_ckpt_ok = True
    for (seq_i, local), (slot, _, _) in zip(checkpoint_local, checkpoints):
        if cp_slots_cpu[seq_i] != -1 and (cp_slots_cpu[seq_i] != slot or cp_offs_cpu[seq_i] != local):
            b12x_ckpt_ok = False
            break
        cp_slots_cpu[seq_i] = slot
        cp_offs_cpu[seq_i] = local
    cap_s = max(16, num_seqs)
    cu_pad = list(starts) + [tokens] * (cap_s - num_seqs)
    cp_slots_pad = cp_slots_cpu + [-1] * (cap_s - num_seqs)
    cp_offs_pad = cp_offs_cpu + [0] * (cap_s - num_seqs)
    has_init = upload([p > 0 for p in prefixes], torch.bool, device)
    # Build padded slot buffers without CPU-GPU sync so all 32 GDP layers reuse them with zero launches.
    b12x_cu = upload(cu_pad, torch.int32, device)
    b12x_cp_idx = upload(cp_slots_pad, torch.int32, device)
    b12x_cp_off = upload(cp_offs_pad, torch.int32, device)
    b12x_ns = upload([num_seqs], torch.int32, device)
    b12x_nt = upload([tokens], torch.int32, device)
    slots32 = slots.to(torch.int32)
    b12x_fin = torch.full((cap_s,), -1, dtype=torch.int32, device=device)
    b12x_fin[:num_seqs].copy_(slots32)
    b12x_init = torch.full((cap_s,), -1, dtype=torch.int32, device=device)
    b12x_init[:num_seqs].copy_(torch.where(has_init, slots32, torch.full_like(slots32, -1)))
    plan = GdnPrefillPlan(
        cu, slots, has_init, lengths,
        upload(indices, cu.dtype, device),
        upload(offsets, torch.int64, device), tuple(checkpoints),
        upload(starts, torch.int64, device), interval,
        # Header: per-sequence lookup offsets. Body: compact snapshot index or-1.
        upload((*checkpoint_starts, *lookup), torch.int64, device),
        upload(checkpoint_indices, torch.int64, device),
        upload([slot for slot, _, _ in checkpoints], torch.int64, device),
        len(unique_checkpoints),
        b12x_ckpt_ok=b12x_ckpt_ok,
        b12x_cu=b12x_cu,
        b12x_init=b12x_init,
        b12x_fin=b12x_fin,
        b12x_cp_idx=b12x_cp_idx,
        b12x_cp_off=b12x_cp_off,
        b12x_ns=b12x_ns,
        b12x_nt=b12x_nt,
        slot_cpu=single_slot,
    )
    if ctx is not None:
        ctx.gdn_plan = plan
    return plan
