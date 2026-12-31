"""Tensor-parallel draft projections while the target decoders are idle.

The output rank keeps the KV ring, convolutions, attention and selector.
The other workers hold output-row slices of the five wide linear maps in
each transformer layer. Concatenate the BF16 rows without summing partials.
"""

from __future__ import annotations

import torch

from hibana.v1.models.glm54.target import fabric
from hibana.v1.models.glm54.target.redistribute import OUTPUT_RANK, WORLD, _send_parameter, share
from hibana.v1.models.glm54.draft import kernels
from hibana.v1.models.glm54.draft.dflash2 import BLOCK_SIZE, TAP_IDS, WINDOW, replay_enabled
from hibana.v1.models.glm54.draft.dflash2_graphs import Replay, capture

_SPECS = [
    (f"layers.{layer}.{suffix}.weight", n, k)
    for layer in range(5)
    for suffix, n, k in (
        ("self_attn.q_proj", 6144, 6144),
        ("self_attn.o_proj", 6144, 6144),
        ("mlp.gate_proj", 12288, 6144),
        ("mlp.up_proj", 12288, 6144),
        ("mlp.down_proj", 6144, 12288),
    )
]


class TapProjection:
    """Project the five replicated target residuals in output-channel shards."""

    def __init__(self, draft):
        rank = fabric.rank()
        if fabric.world_size() != WORLD or (rank == OUTPUT_RANK) != (draft is not None):
            raise ValueError("Tap projection requires TP4 and the draft on rank 3")
        width = 6144 // WORLD
        self.weight = None
        for peer in range(WORLD):
            if draft is not None:
                part = draft.weights["fc.weight"].narrow(0, peer * width, width)
            else:
                part = torch.empty(width, len(TAP_IDS) * 6144, device="cuda", dtype=torch.bfloat16)
            if peer != OUTPUT_RANK:
                _send_parameter(part, OUTPUT_RANK)
            if rank == peer:
                self.weight = part
            del part

    def __call__(self, taps):
        context = torch.cat([taps[i] for i in TAP_IDS], dim=-1)
        n = len(context)
        if not 1 <= n <= BLOCK_SIZE:
            raise ValueError("Expected one target verification block")
        if n < BLOCK_SIZE:
            context = torch.nn.functional.pad(context, (0, 0, 0, BLOCK_SIZE - n))
        local = kernels.linear(context, self.weight, min_channels=1536)
        return fabric.all_gather(local)[:n]


class DraftParallel:
    """The eight-row, long-context DFlash2 proposal graph on a four-rank ring."""

    conv = staticmethod(kernels.conv)
    join = staticmethod(kernels.join)
    scores = staticmethod(kernels.scores)

    def __init__(self, draft, parts=2, *, compact=False):
        self.parts, self.rank = parts, fabric.rank()
        self.compact = compact
        self.first = WORLD - parts
        self.owner = self.rank == OUTPUT_RANK
        if parts not in (2, 4) or fabric.world_size() != WORLD or self.owner != (draft is not None):
            raise ValueError("Expected a TP4 group, a two- or four-way projection, and a draft on rank 3")
        self.draft = draft
        self.weights = []
        for name, n, k in _SPECS:
            if self.owner:
                source = draft.weights[name]
                assert source.shape == (n, k) and source.is_contiguous()
            width = n // parts
            local = None
            for peer in range(self.first, OUTPUT_RANK):
                start = (peer - self.first) * width
                part = (
                    source[start : start + width]
                    if self.owner
                    else torch.empty(width, k, device="cuda", dtype=torch.bfloat16)
                )
                _send_parameter(part, OUTPUT_RANK)
                if self.rank == peer:
                    local = part
                del part
            if self.owner:
                local = source[-width:]
                if compact:
                    # The other slices now live on their workers. A view would
                    # retain all output channels in the source allocation.
                    local = local.clone()
                    draft.weights[name] = local
            self.weights.append(local)
        if self.owner and compact:
            draft.sharded = True
        self.stream = torch.cuda.Stream()
        self.reset()
        torch.cuda.synchronize()
        fabric.barrier()

    def reset(self):
        self.graph = self.output = self.stage = self.shared_x = None
        self.short_graph = None

    def linear(self, x, weight):
        i = self.cursor
        self.cursor += 1
        name, n, k = _SPECS[i]
        if self.owner and (weight is not self.draft.weights[name] or x.shape != (BLOCK_SIZE, k)):
            raise ValueError(f"Unexpected DFlash2 projection at {name}")
        if not name.endswith("mlp.up_proj.weight"):
            if x is None:
                x = torch.empty(BLOCK_SIZE, k, device="cuda", dtype=torch.bfloat16)
            self.shared_x = share(x, OUTPUT_RANK)
        # The gate and up projections always see the same normalized rows.
        if self.weights[i] is None:
            result = torch.empty(BLOCK_SIZE, n // self.parts, device="cuda", dtype=torch.bfloat16)
        else:
            result = kernels.linear(self.shared_x, self.weights[i], min_channels=1536)
        joined = fabric.all_gather(result)
        if self.owner:
            return joined[:, -n:].contiguous()
        return None

    def _run(self):
        self.cursor = 0
        if self.owner:
            out = self.stage._hidden(self.draft)[1:]
        else:
            for _ in _SPECS:
                self.linear(None, None)
            out = None
        assert self.cursor == len(_SPECS)
        self.shared_x = None
        return out

    def proposal_hidden(self, anchor, embed=None, *, short=False):
        """All ranks enter. Return the candidate block and hidden rows on rank 3."""
        if self.owner:
            if short != (self.draft.end < WINDOW - 1) or not replay_enabled("triton", self.draft.end):
                raise ValueError("Distributed draft graph and history length disagree")
            if self.stage is None:
                self.stage = Replay(self.draft, "triton")
                self.stage.ops = self
            self.stage._stage(self.draft, anchor, embed)
        if short:
            from hibana.v1.models.glm54.draft.dflash2_graphs import ShortReplay

            if self.short_graph is None:
                self.short_graph = ShortReplay(self.stream, self.draft)
            hidden = self.short_graph.run(self.stage, worker=self)
            if self.owner:
                return self.stage.block.clone(), hidden
            return None, None
        if self.graph is None:
            fabric.barrier()
            self.graph, self.output = capture(self._run, self.stream)
            fabric.barrier()
        self.graph.replay()
        if self.owner:
            return self.stage.block.clone(), self.output.clone()
        return None, None
