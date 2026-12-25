"""CUDA graph replay of target verification with a mutable absolute position."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from hibana.v1.models.glm54.target import fabric


@dataclass
class Position:
    cursor: torch.Tensor
    positions: torch.Tensor
    sparse: bool
    limit: int
    embedding: torch.Tensor | None = None


def position(cursor, n, sparse, limit, embedding=None):
    absolute = torch.arange(n, device=cursor.device, dtype=torch.int64) + cursor
    return Position(cursor, absolute, sparse, limit, embedding)


class VerifyReplay:
    """Capture one graph per (width, sparse/dense) with fixed shapes across rounds.

    Every launch overwrites the current candidate rows. All state before the
    cursor is read-only, including when the graph is being prepared.
    """

    def __init__(self, model):
        self.model = model
        self.graphs = {}

    def _embedded(self, ids):
        if getattr(self.model, "tensor_parallel", False) and self.model.rank == 3:
            return self.model.draft_embed(ids)
        return None

    def _capture(self, ids, start, sparse):
        model = self.model
        begin = time.monotonic()
        cursor = torch.tensor([start], dtype=torch.int32, device=ids.device)
        tokens = ids.clone()
        embedding = self._embedded(tokens)

        def run():
            pos = position(cursor, len(ids), sparse, model.capacity, embedding)
            return model.forward(tokens, pos)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                run()
        stream.synchronize()
        fabric.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        fabric.barrier()
        self.graphs[len(ids), sparse] = (graph, tokens, cursor, embedding, output)
        print(
            f"captured rank={model.rank} rows={len(ids)} sparse={sparse} "
            f"seconds={time.monotonic() - begin:.3f}",
            flush=True,
        )

    def forward(self, ids, start):
        stop = start + len(ids)
        if start < 0 or stop > self.model.capacity:
            raise ValueError("Verify span outside cache")
        sparse = stop > 2048
        key = len(ids), sparse
        if key not in self.graphs:
            self._capture(ids, start, sparse)
        graph, tokens, cursor, embedding, output = self.graphs[key]
        tokens.copy_(ids)
        cursor.fill_(start)
        if embedding is not None:
            embedding.copy_(self._embedded(ids))
        graph.replay()
        return output
