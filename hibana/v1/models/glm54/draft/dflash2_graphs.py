"""Lazy CUDA graphs with dynamic absolute positions and ring addresses."""

from __future__ import annotations

from typing import TYPE_CHECKING
from weakref import proxy

import torch
import torch.nn.functional as F
from torch import Tensor

from hibana.v1.models.glm54.draft.dflash2 import BLOCK_SIZE, greedy_path, replay_enabled

if TYPE_CHECKING:
    from hibana.v1.models.glm54.draft.dflash2 import DFlash2, Projection


def capture(fn, stream: torch.cuda.Stream):
    """Warm up on a side stream, retain output storage and avoid global cache eviction."""
    current = torch.cuda.current_stream(stream.device)
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
        stream.synchronize()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            output = fn()
        finally:
            graph.capture_end()
    current.wait_stream(stream)
    return graph, output


class Replay:
    """Graph storage for one request stream. The model owns the actual KV ring."""

    def __init__(self, model: DFlash2, mode: str):
        self.ops = None
        if mode == "triton":
            from hibana.v1.models.glm54.draft import kernels

            self.ops = kernels
        self.linear = F.linear if self.ops is None else self.ops.linear
        self.min_history = 1 if replay_enabled(mode, 1) else model.history
        self.short_graph = None
        device = model.device
        self.stream = torch.cuda.Stream(device=device)
        self.position = torch.empty((), device=device, dtype=torch.long)
        self.rows = torch.arange(BLOCK_SIZE, device=device)
        self.offsets = torch.arange(-model.history, 0, device=device)
        relative = torch.arange(-model.history, BLOCK_SIZE, device=device)
        self.mask = relative[None, :] < self.rows[:, None] - model.history
        self.context = torch.zeros(
            BLOCK_SIZE, model.weights["fc.weight"].shape[1], device=device, dtype=model.dtype
        )
        self.block = torch.full((BLOCK_SIZE,), model.mask_token, device=device, dtype=torch.long)
        self.embedded = torch.empty(BLOCK_SIZE, model.hidden, device=device, dtype=model.dtype)
        self.ingest_graph = self.proposal_graph = self.head = None
        self.fc_graph = None
        self.hidden_graph = self.select_graph = None

    def _project(self, model: DFlash2, projected=False):
        positions = self.position + self.rows
        fc = self.fc if projected else self.linear(self.context, model.weights["fc.weight"])
        hidden = model._norm(fc, "hidden_norm.weight")
        angles = model._angles_at(positions)
        kv = []
        for i in range(model.layers):
            kv.extend(model._kv(hidden, f"layers.{i}.self_attn.", angles))
        staged = torch.stack(kv).view(model.layers, 2, BLOCK_SIZE, model.kv_heads, model.head_dim)
        return positions % model.capacity, staged

    def ingest(self, model: DFlash2, context: Tensor, first: int, *, projected=False):
        # Projection is independent across rows. Unused rows never reach the ring.
        n = len(context)
        self.position.fill_(first)
        if projected:
            if self.fc_graph is None:
                self.fc = context.new_zeros((BLOCK_SIZE, model.hidden))
            self.fc[:n].copy_(context)
            if self.fc_graph is None:
                self.fc_graph, self.fc_kv = capture(lambda: self._project(model, True), self.stream)
            self.fc_graph.replay()
            slots, kv = self.fc_kv
        else:
            self.context[:n].copy_(context)
            if self.ingest_graph is None:
                self.ingest_graph, self.projected = capture(lambda: self._project(model), self.stream)
            self.ingest_graph.replay()
            slots, kv = self.projected
        model._cache.index_copy_(2, slots[:n], kv[:, :, :n])

    def _hidden(self, model: DFlash2):
        angles = model._angles_at(self.rows + self.position)
        slots = (self.offsets + self.position) % model.capacity
        return model._decode(self.embedded, angles, slots, self.mask, self.ops)

    def _draft(self, model: DFlash2):
        hidden = self._hidden(model)
        return greedy_path(*model._select(self.block, hidden[1:], self.head, self.linear))

    def _stage(self, model: DFlash2, anchor: int | Tensor, embed: Projection):
        if isinstance(anchor, Tensor):
            self.block[:1].copy_(anchor.reshape(1))
        else:
            self.block[0].fill_(anchor)
        # The callback may access the target embedding through a host mmap.
        # Resolve it once per request outside the graph in either case.
        self.embedded.copy_(model._embed(self.block, embed))
        self.position.fill_(model.end)

    def proposal_hidden(self, model: DFlash2, anchor: int | Tensor, embed: Projection):
        self._stage(model, anchor, embed)
        if model.end < model.history:
            if self.short_graph is None:
                self.short_graph = ShortReplay(self.stream, model)
            return self.block.clone(), self.short_graph.run(self)
        if self.hidden_graph is None:
            self.hidden_graph, self.hidden = capture(lambda: self._hidden(model)[1:], self.stream)
        self.hidden_graph.replay()
        # A later proposal may reuse both graph buffers before selection.
        return self.block.clone(), self.hidden.clone()

    def proposal_select(
        self, model: DFlash2, block: Tensor, hidden: Tensor, logits: Tensor, *, confidence=False
    ):
        if self.select_graph is not None and self.select_confidence != confidence:
            self.select_graph = self.selected = None
        if self.select_graph is None:
            self.select_inputs = tuple(
                torch.empty_like(t, memory_format=torch.contiguous_format) for t in (block, hidden, logits)
            )
        for dst, src in zip(self.select_inputs, (block, hidden, logits)):
            dst.copy_(src)
        if self.select_graph is None:
            self.select_confidence = confidence
            self.select_graph, self.selected = capture(
                lambda: greedy_path(*model._score_logits(*self.select_inputs), confidence=confidence),
                self.stream,
            )
        self.select_graph.replay()
        if confidence:
            return tuple(x.clone() for x in self.selected)
        return self.selected.clone()

    def propose(self, model: DFlash2, anchor: int | Tensor, embed: Projection, head: Tensor):
        if model.end < model.history:
            block, hidden = self.proposal_hidden(model, anchor, embed)
            return self.proposal_select(model, block, hidden, self.linear(hidden, head))
        self._stage(model, anchor, embed)
        if self.proposal_graph is None or head is not self.head:
            self.proposal_graph = None
            self.head = head
            self.proposal_graph, self.proposal = capture(lambda: self._draft(model), self.stream)
        self.proposal_graph.replay()
        return self.proposal.clone()


class ShortReplay:
    """Six fixed graphs with exact-length attention between them.

    Padding the short-context GEMMs changes their reduction order on GB10.
    Capture the convolutions and wide projections instead. One set of graphs
    covers every partial window and uses the device position for rotary phases.
    The host already tracks the committed length, so slicing live KV needs no
    device synchronization. On TP workers only the owner evaluates attention.
    """

    def __init__(self, stream: torch.cuda.Stream, model: DFlash2 | None):
        self.stream = stream
        self.model = proxy(model) if model is not None else None
        self.layers = model.layers if model is not None else 5
        self.graphs = [None] * (self.layers + 1)
        self.outputs = [None] * (self.layers + 1)
        if model is not None:
            self.attended = torch.empty(BLOCK_SIZE, model.hidden, dtype=model.dtype, device=model.device)

    def _compute(self, phase: int, stage: Replay):
        model = self.model
        if phase == 0:
            x = stage.embedded
            self.angles = model._angles_at(stage.rows + stage.position)
        else:
            x, _, _, _, coeff = self.outputs[phase - 1]
            x = model._post_attention(phase - 1, x, self.attended, coeff, stage.ops)
        if phase == self.layers:
            return model._norm(x, "norm.weight")[1:]
        return x, *model._qkv(phase, x, self.angles, stage.ops)

    def _phase(self, phase: int, stage: Replay | None, worker):
        if worker is None:
            return self._compute(phase, stage)
        # Each layer issues Q, O, gate, up and down. Break after each Q.
        # Reset on every warmup and capture to keep all ranks in lockstep.
        start, stop = max(0, phase * 5 - 4), min(self.layers * 5, phase * 5 + 1)
        worker.cursor = start
        output = None
        if self.model is None:
            for _ in range(start, stop):
                worker.linear(None, None)
        else:
            output = self._compute(phase, stage)
        if worker.cursor != stop:
            raise RuntimeError("Unexpected DFlash2 parallel projection count")
        worker.shared_x = None
        return output

    def run(self, stage: Replay | None, *, worker=None) -> Tensor | None:
        model = self.model
        if model is not None:
            length = model.end
            if not 0 < length < model.history:
                raise ValueError("Short draft replay expects a partial window")
            mask = stage.mask[:, model.history - length :]
        for i in range(self.layers + 1):
            if self.graphs[i] is None:
                self.graphs[i], self.outputs[i] = capture(lambda: self._phase(i, stage, worker), self.stream)
            self.graphs[i].replay()
            if model is not None and i < self.layers:
                _, q, k, v, _ = self.outputs[i]
                # A partial window always begins at zero, including after a
                # speculative rewind. Never expose rejected or uninitialized KV.
                cached_k, cached_v = model._cache[i, :, :length].unbind(0)
                k = torch.cat((cached_k, k))
                v = torch.cat((cached_v, v))
                self.attended.copy_(model._attend(q, k, v, mask))
        return self.outputs[-1].clone() if model is not None else None
