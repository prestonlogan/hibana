"""What an engine supplies and what the shared runtime calls.

`Engine` is the whole surface between the two: the registry finds one by target name.
`Round` and `CachePolicy` are interfaces with safe defaults and one level of inheritance: an engine subclasses them,
never another engine's class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator, Protocol

from hibana.v1.runtime import acceptance, checkpoints

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine.contracts import Proposer, ProposerContext
    from hibana.engine.request import Request
    from hibana.target import Target


@dataclass(frozen=True)
class Engine:
    name: str
    load: Callable[[Target, Path], object]  # the model, weights on the device
    drafter: Callable[[SpecConfig, object, ProposerContext, int, int], Proposer]  # (spec, model, context, KV pages, padding rows)
    round: type[Round]
    decode_graphs: type[DecodeGraphs]
    cache_policy: CachePolicy
    kernels: tuple[Callable, ...] = ()  # the loaders of the extensions its first uses call (kernels/builds.py)


class DecodeGraphs(Protocol):
    """The captured one-token step, driven by `Executor.decode_step`."""

    variants: tuple[str, ...]  # what `variant(seqs)` may return and still replay; any other batch runs eagerly

    def __init__(self, executor) -> None: ...
    def capture(self, log=None) -> None: ...
    def run(self, tokens, positions, slots, out_pages, pages, *, return_features=False, side=None, variant="dense",
            rope_positions=None): ...


class VerifyGraphs(Protocol):
    """The captured verification of one depth. Device acceptance (engine/accept_graphs.py) reads the static outputs
    `_st[size]`: tokens, pages, slots, norm, features, argmax and logits."""

    s_len: int  # verified rows a request: the depth + 1
    sizes: tuple[int, ...]
    variants: tuple[str, ...]
    _st: dict[int, dict]

    def pick(self, b: int) -> int: ...


class Round:
    """One speculative round: draft, verify, accept, commit, feed back. An engine writes `capture_graphs` and `round`;
    this holds only the counters and the pass-throughs the executor, the server and device acceptance read."""

    on_wait = None  # the engine loop's hook: it hands streamed tokens over while the host waits for the GPU
    depth_policy = None  # `choose(reqs)`: the drafts a round verifies, 0 for plain decode; None: always the round's own
    timing = False  # CLI benchmarks set it; a prototype round reports no phase split

    def __init__(self, executor, proposer: Proposer):
        self.ex, self.proposer, self.device = executor, proposer, executor.device
        self.k, self.steps = proposer.k, proposer.k + 1
        self.reset_stats()

    # ---- an engine writes these ----
    def capture_graphs(self, log=None) -> None:
        raise NotImplementedError

    def round(self, reqs: list[Request]) -> None:
        raise NotImplementedError

    @property
    def bytes(self) -> int:
        """The verify buffers this round allocated."""
        raise NotImplementedError

    # ---- the drafter, as the executor's prefill and plain decode reach it ----
    def ingest_prefill(self, req, ids, start, result) -> None:
        self.proposer.ingest_prefill(req, ids, start, result)

    def start(self, req, token) -> None:
        self.proposer.start(req, token)

    def ready(self, req) -> bool:
        return self.proposer.ready(req)

    # ---- bookkeeping ----
    _confidence_rows = staticmethod(acceptance.confidence_rows)  # device acceptance reads it here

    def waiting(self) -> None:
        if self.on_wait is not None:
            self.on_wait()

    def reset_stats(self) -> None:
        self.rounds = self.proposed = self.accepted = self.emitted = self.relaxed_accepts = 0
        self.draft_seconds = self.verify_seconds = self.accept_seconds = 0.0

    def stats(self) -> dict:
        r = max(1, self.rounds)
        return {"rounds": self.rounds, "proposed": self.proposed, "accepted": self.accepted, "emitted": self.emitted,
                "accept_rate": self.accepted / max(1, self.proposed), "tokens_per_round": self.emitted / r,
                "relaxed_accepts": self.relaxed_accepts, "verify_buffer_bytes": self.bytes,
                "round_ms": 1000 * (self.draft_seconds + self.verify_seconds + self.accept_seconds) / r}


class CachePolicy:
    """Where an engine's requests leave resumable state. The mechanism (radix tree, pools, SSD tier) is shared."""

    grid = 64  # tokens: a prefill forward can snapshot the recurrent state only at multiples of this past its start

    def checkpoints(self, req: Request, start: int, end: int) -> list[tuple[int, bool]]:
        """The snapshots the prefill forward [start, end) places, as (position, spare), in allocation order."""
        return checkpoints.place(req, start, end, self.grid)


class LauncherSettings(Protocol):
    """An engine's settings.py, read by the launcher before torch is imported."""

    config: ModuleType  # pinned checkpoint metadata used by the launcher
    DEFAULTS: dict  # its HIBANA_* defaults and what the launcher asks of it (launch/settings.TARGET_SETTINGS)
    LOAD_PEAK_KIB: int  # the MemAvailable loading takes

    def apply_defaults(self, values: dict[str, str], explicit: dict[str, str]) -> None: ...
    def problems(self, values: dict[str, str], tp: int = 1) -> Iterator[str]: ...


class Chat(Protocol):
    """An engine's chat.py. The server owns the API; this says how the model frames a turn."""

    FORMAT: str  # how a reply is framed; the server picks the parser by it (api/parsers)
    STOP_TOKENS: tuple[int, ...]
    EFFORTS: dict[str, str]  # a client's effort level -> the template's; empty: the API's own mapping

    def tokenizer(self, snap: Path): ...
    def template(self, snap: Path): ...


class SchedulerHooks(Protocol):
    """What the scheduler and the loop call on an executor beyond `engine.contracts.ExecutionBackend`; today they find
    these with `getattr`, so a new executor learns of them only by reading scheduler.py and loop.py."""

    def prefetch(self, prompt_ids: list[int], reserve_tokens: int = 0) -> bool: ...
    def prefill_ready(self, req: Request, n: int, wait: bool) -> int: ...
    def cache_step(self, prefilling: bool = False) -> None: ...
    def await_restore(self, timeout: float = 0.01) -> None: ...
    def forget(self, req: Request) -> None: ...
    def flush_cache(self) -> None: ...
