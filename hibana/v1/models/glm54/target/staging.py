"""Start TP4 loading while the stage-local fetchers publish verified files."""

import time

import torch
import torch.distributed as dist

from hibana.v1.models.glm54.target import fabric
from hibana.v1.models.glm54.target.layout import BOUNDS
from hibana.v1.models.glm54.target.redistribute import groups


class Schedule:
    """Advance all workers from the same availability mask at each round."""

    def __init__(self):
        self.projections = set(range(78))
        self.experts = [set(range(max(lo, 3), hi)) for lo, hi in zip(BOUNDS, BOUNDS[1:])]

    def pending(self):
        return bool(self.projections or any(self.experts))

    def advance(self, projections, experts):
        ready = self.projections.intersection(projections)
        self.projections -= ready
        groups_ready = []
        while any(self.experts):
            # Keep at least one final group until all projections are resident.
            if self.projections and max(map(len, self.experts)) <= 1:
                break
            group = tuple(min((s & experts) - self.projections, default=None) for s in self.experts)
            # Each active source contributes one layer. Do not create an
            # extra group just because one machine is still downloading.
            if any(i is None and s for i, s in zip(group, self.experts, strict=True)):
                break
            for i, remaining in zip(group, self.experts, strict=True):
                remaining.discard(i)
            groups_ready.append(group)
        return sorted(ready), groups_ready


def _required(reader, rank):
    files = {}
    for i in range(BOUNDS[rank], BOUNDS[rank + 1]):
        names = reader.by_layer[i]
        for routed in (False, True):
            if i < 3 and routed:
                continue
            paths = {reader.files[key] for key in names if (".mlp.experts." in key) == routed}
            if not paths:
                raise ValueError(f"Missing tensor assignments for layer {i}, routed={routed}")
            files[i + 78 * routed] = paths
    return files


def _available(reader, files, expired):
    # Only atomic final filenames count. Partial files have extra suffixes.
    present = {p.name for p in reader.path.glob("model-*-of-*.safetensors") if p.is_file()}
    with torch.inference_mode(False):
        flags = torch.zeros(157, dtype=torch.int32)
        for key, required in files.items():
            flags[key] = int(required <= present)
        flags[-1] = int(expired)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=fabric.control_group())
        projection = set(flags[:78].nonzero().flatten().tolist())
        experts = set(flags[78:156].nonzero().flatten().tolist())
        return projection, experts, bool(flags[-1])


def batches(reader, wait_seconds):
    """Yield projection IDs then physical expert groups. Require all before returning."""
    if not wait_seconds:
        yield range(78), list(groups())
        return
    rank = fabric.rank()
    files = _required(reader, rank)
    schedule = Schedule()
    deadline = time.monotonic() + wait_seconds
    next_update = 0
    while schedule.pending():
        p, e, expired = _available(reader, files, time.monotonic() >= deadline)
        layers, blocks = schedule.advance(p, e)
        if layers or blocks:
            yield layers, blocks
            continue
        counts = [len(s) for s in schedule.experts]
        if expired:
            raise TimeoutError(
                f"Checkpoint incomplete, missing layers {sorted(schedule.projections)}, "
                f"remaining routed layers by source {counts}"
            )
        if rank == 0 and time.monotonic() >= next_update:
            print(
                f"STAGING projections={78 - len(schedule.projections)}/78 "
                f"routed={75 - sum(counts)}/75 pending_by_source={counts}",
                flush=True,
            )
            next_update = time.monotonic() + 60
        time.sleep(5)
