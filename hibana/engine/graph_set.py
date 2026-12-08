"""Shared CUDA-graph bookkeeping: the batch bucket a batch pads to, and warm-up-then-capture.

Decode, verification, device acceptance and both draft bodies keep their own
static buffers and bodies; this module holds the parts they all repeated.
"""

from __future__ import annotations

from typing import Callable

import torch


def pick(sizes: tuple[int, ...], b: int) -> int:
    """The smallest captured batch size that holds b rows."""
    for s in sizes:
        if s >= b:
            return s
    raise ValueError(f"batch {b} exceeds captured sizes {sizes}")


def capture(pool, body: Callable[[], None], warmup: Callable[[], None] | None = None, rounds: int = 2) -> torch.cuda.CUDAGraph:
    """Run `warmup` (default: `body`) `rounds` times so Triton/FlashInfer JIT and the allocator settle, then
    capture `body` into a graph that allocates from `pool`."""
    warm = body if warmup is None else warmup
    for _ in range(rounds):
        warm()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        body()
    torch.cuda.synchronize()
    return graph


_BREAK: list = [None]


def layer_break(index: int) -> None:
    """A model's layer loop calls this after layer `index`. Inside `capture_chunks` at one of its break layers it ends
    the graph being captured and begins the next; elsewhere it does nothing."""
    hook = _BREAK[0]
    if hook is not None:
        hook(index)


def capture_chunks(pool, body: Callable[[], None], breaks, warmup: Callable[[], None] | None = None,
                   rounds: int = 2) -> tuple[torch.cuda.CUDAGraph, ...]:
    """`capture` cut into consecutive graphs after the layers in `breaks` (the same kernels in the same order, one
    stream): replayed in order they do what the single graph does, and the GPU starts the first chunk while the host
    still launches the later ones (a graph's kernels start only once its whole launch is submitted)."""
    warm = body if warmup is None else warmup
    for _ in range(rounds):
        warm()
    torch.cuda.synchronize()
    breaks = set(breaks)
    graphs = [torch.cuda.CUDAGraph()]

    def hook(index):
        if index in breaks:
            graphs[-1].capture_end()
            graphs.append(torch.cuda.CUDAGraph())
            graphs[-1].capture_begin(pool=pool)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graphs[0].capture_begin(pool=pool)
        _BREAK[0] = hook
        try:
            body()
        finally:
            _BREAK[0] = None
        graphs[-1].capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return tuple(graphs)


def replay(graph) -> None:
    """Replay a graph or, in order, a `capture_chunks` tuple."""
    if isinstance(graph, tuple):
        for g in graph:
            g.replay()
    else:
        graph.replay()


def time_replay(graph: torch.cuda.CUDAGraph, rounds: int = 7) -> float:
    """Median ms of a replay of `graph` (three replays warm it first): the costs engine/depth.RowBudget decides from."""
    for _ in range(3):
        graph.replay()
    times = []
    for _ in range(rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]
