"""One prompt forward's sequences and the recurrent snapshots inside it, as every recurrent layer's kernels read them."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from math import gcd

import torch

from hibana.engine.context import ForwardContext
from hibana.engine.upload import upload

GRID = 64  # tokens: a snapshot sits at a multiple of this past its forward's start


@dataclass(frozen=True)
class PrefillPlan:
    starts: torch.Tensor  # int32 [N + 1]: where each sequence's rows start
    slots: torch.Tensor  # int32 [N]: its state slot
    resumed: torch.Tensor  # bool [N]: the slot holds the state of its earlier tokens
    lengths: tuple[int, ...]
    conv_windows: tuple[tuple[int, int], ...]  # (snapshot's slot, the row its window ends before)
    interval: int  # tokens between the boundaries `snapshot_lookup` lists; 0 without snapshots
    snapshot_lookup: torch.Tensor  # int64: each sequence's offset, then each boundary's packed snapshot or -1
    snapshot_rows: torch.Tensor  # int64: the packed snapshot each slot of `snapshot_slots` takes
    snapshot_slots: torch.Tensor
    snapshots: int


def prefill_plan(ctx: ForwardContext, tokens: int, device: torch.device) -> PrefillPlan:
    """The context's plan, built once for all its layers."""
    if ctx.gdn_plan is not None:
        return ctx.gdn_plan
    if ctx.batched:
        lengths, prefixes = tuple(ctx.seq_lens), tuple(ctx.seq_prefix_lens)
        starts, slots, owners = ctx.cu_seqlens, ctx.seq_slots, ctx.checkpoint_seqs
    else:
        lengths, prefixes = (tokens,), (ctx.prefix_len,)
        starts, slots = upload([0, tokens], torch.int32, device), upload([ctx.slot], torch.int32, device)
        owners = [0] * len(ctx.checkpoint_positions)
    if sum(lengths) != tokens:
        raise ValueError(f"{tokens} rows for sequences of {lengths}")
    offsets = (0, *accumulate(lengths))
    wanted = [(i, position - prefixes[i]) for position, i in zip(ctx.checkpoint_positions, owners, strict=True)]
    if any(at % GRID or not 0 < at < lengths[i] for i, at in wanted):
        raise ValueError(f"a snapshot must sit at an interior multiple of {GRID} tokens: {wanted}")
    interval = gcd(*(at for _, at in wanted)) if wanted else 0
    first = (0, *accumulate(n // interval for n in lengths)) if interval else (0,) * (len(lengths) + 1)
    packed = {boundary: j for j, boundary in enumerate(sorted(set(wanted)))}
    lookup = [-1] * first[-1]
    for (i, at), j in packed.items():
        lookup[first[i] + at // interval - 1] = j
    ctx.gdn_plan = PrefillPlan(
        starts, slots, upload([p > 0 for p in prefixes], torch.bool, device), lengths,
        tuple((slot, offsets[i] + at) for slot, (i, at) in zip(ctx.checkpoint_slots, wanted, strict=True)), interval,
        upload((*first, *lookup), torch.int64, device), upload([packed[b] for b in wanted], torch.int64, device),
        upload(list(ctx.checkpoint_slots), torch.int64, device), len(packed))
    return ctx.gdn_plan
