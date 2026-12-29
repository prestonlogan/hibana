"""Copy proposer: draft by repeating an earlier occurrence of the recent suffix.

The index is per request over the request's own token history (prompt plus committed
output). A match takes the shortest key (``key`` tokens) ending at the pending
position, finds its most recent earlier occurrence, extends the key backwards while
the tokens agree, and proposes the tokens that followed the occurrence. The replay in
Trial 130 showed acceptance rises steeply with the matched key length, so the hybrid
uses a copy draft only when the key is at least ``min_key`` long.

Copy drafts are point masses (no law): exact verification accepts a token with the
target's own probability, so the emitted distribution is unchanged for any drafting.
"""

from __future__ import annotations

import sys

import torch

from hibana.engine.contracts import ProposerRequirements
from hibana.engine.rejection import Proposal

MAX_KEY = 64  # longest key a match may extend to
MAX_DRAFT = 8  # longest continuation a match offers


class CopyIndex:
    """A request's token history and the last occurrence of every `key`-gram in it."""

    def __init__(self, key: int = 3, horizon: int = 65536):
        self.key = key
        self.horizon = horizon
        self.tokens: list[int] = []
        self.seen = 0  # history tokens indexed so far; `tokens` holds fewer after a rebuild drops the oldest
        self.last: dict[tuple, int] = {}  # key-gram -> end position of its latest occurrence

    def _index(self, end: int) -> None:
        k = self.key
        if end >= k:
            self.last[tuple(self.tokens[end - k:end])] = end

    def _rebuild(self) -> None:
        self.tokens = self.tokens[max(0, len(self.tokens) - self.horizon):]
        self.last.clear()
        for end in range(self.key, len(self.tokens)):
            self._index(end)

    def append(self, toks) -> None:
        for t in toks:
            self.tokens.append(int(t))
            # index the key ending at the previous token: the key ending at the end
            # itself stays unindexed until the next token, so a lookup never finds
            # the query's own position as the latest occurrence
            self._index(len(self.tokens) - 1)
        self.seen += len(toks)
        if len(self.tokens) > 2 * self.horizon:
            self._rebuild()

    def match(self, max_draft: int = MAX_DRAFT) -> tuple[int, int, int] | None:
        """(occurrence end, key length, available continuation) of the latest earlier occurrence."""
        m = len(self.tokens)
        k = self.key
        if m < 2 * k:
            return None
        pos = self.last.get(tuple(self.tokens[m - k:m]))
        if pos is None or pos >= m:
            return None
        L = k
        while L < MAX_KEY and pos - L - 1 >= 0 and self.tokens[pos - L - 1] == self.tokens[m - L - 1]:
            L += 1
        return pos, L, min(pos + max_draft, m) - pos


class CopyProposer:
    """Standalone copy proposer (no draft head): every row drafts by copying."""

    def __init__(self, context, k: int = 3, key: int = 3, min_key: int = 6, horizon: int = 65536):
        self.context = context
        self.k = k
        self.key, self.min_key, self.horizon = key, min_key, horizon
        self.requirements = ProposerRequirements(name="copy", greedy_only=False, max_depth=MAX_DRAFT)
        self.indexes: dict[int, CopyIndex] = {}
        # served counters (printed every REPORT rounds; the trial reads them from the server log)
        self.rounds = self.fired = 0
        self.hist: dict[int, int] = {}

    REPORT = 64

    def _report(self) -> None:
        if self.rounds % self.REPORT == 0:
            print(f"[copy] rounds={self.rounds} fired={self.fired} hist={dict(sorted(self.hist.items()))}",
                  file=sys.stderr, flush=True)

    def _index_for(self, req) -> CopyIndex:
        idx = self.indexes.get(id(req))
        if idx is None:
            idx = self.indexes[id(req)] = CopyIndex(self.key, self.horizon)
        # `seen`, not len(idx.tokens): past 2 * horizon tokens a rebuild shortens the list, and counting from it
        # indexed the rest of the history again every round (52 ms a round at 136K tokens, 97 ms at 200K)
        prompt, output = req.prompt_ids, req.output_ids
        if len(prompt) + len(output) > idx.seen:
            new = list(prompt[idx.seen:]) if idx.seen < len(prompt) else []
            idx.append(new + list(output[max(0, idx.seen - len(prompt)):]))
        return idx

    def _hit(self, req, depth: int):
        idx = self._index_for(req)
        hit = idx.match(depth)
        if hit is None:
            return None
        pos, L, avail = hit
        if L < self.min_key or avail < depth:
            return None
        # an image's placeholders sit in prompt_ids as negative ids (engine/media.py): drafting one
        # indexes the embedding out of range, a device-side assert that stops the engine
        if min(idx.tokens[pos:pos + depth], default=0) < 0:
            return None
        return idx, pos, L

    def peek(self, req, depth: int) -> int | None:
        """The matched key length if a copy draft would fire at `depth` (no side effects)."""
        hit = self._hit(req, depth)
        return None if hit is None else hit[2]

    def draft(self, req, depth: int) -> list[int] | None:
        hit = self._hit(req, depth)
        if hit is None:
            return None
        idx, pos, L = hit
        self.fired += 1
        self.hist[min(L, 12)] = self.hist.get(min(L, 12), 0) + 1
        return idx.tokens[pos:pos + depth]

    # ---- lifecycle ----
    def ready(self, req) -> bool:
        return True

    def ingest_prefill(self, req, ids, start, result) -> None:
        pass  # propose() syncs from prompt_ids and output_ids

    def start(self, req, token) -> None:
        pass

    def propose(self, requests, pages, inputs, *, graphs, depth=None):
        depth = self.k if depth is None else depth
        self.rounds += 1
        self._report()
        rows = [self.draft(r, depth) or [0] * depth for r in requests]
        return Proposal(torch.tensor(rows, dtype=torch.int64, device=inputs.tokens.device))

    def accepted_batch(self, requests, emitted, features) -> None:
        pass  # propose() syncs from prompt_ids and output_ids

    def prepare_release(self, req, snapshot) -> None:
        pass

    def release(self, req) -> None:
        self.indexes.pop(id(req), None)

    def capture_graphs(self, log=None, depths=None) -> None:
        pass


class CopyDepth:
    """The base depth policy, but a deep round when a long copy match is pending.

    A copy draft can fill `deep` columns only when the continuation covers them, and the
    replay survival curve says the extra rows pay for themselves from a key of 8 tokens on
    (L>=8: 3.6 expected accepted over 8 columns at ~51 ms, against 1.3 over 3 at ~37 ms).
    Buckets other than one keep the base depth: the hybrid only overrides single requests.
    """

    def __init__(self, base, copy, deep: int = 8):
        self.base, self.copy, self.deep = base, copy, deep
        # An adaptive base learns each request's acceptance; None keeps a fixed base from being asked.
        self.observe = self._observe if hasattr(base, "observe") else None

    def _observe(self, request, depth: int, accepted: int) -> None:
        if depth != self.deep:  # a deep round tested a copy, which says nothing about the drafter
            self.base.observe(request, depth, accepted)

    @property
    def depth(self) -> int:
        return self.base.depth

    @property
    def depths(self):
        return getattr(self.base, "depths", None)

    @property
    def verify_depths(self) -> tuple[int, ...]:
        base = getattr(self.base, "verify_depths", None) or (self.base.depth,)
        return tuple(sorted(set(base) | {self.deep}))

    def choose(self, requests) -> int:
        k = self.base.choose(requests)
        if len(requests) != 1 or not k or self.copy.peek(requests[0], self.deep) is None:
            return k
        return self.deep

    def sizes_for(self, depth: int, sizes: tuple[int, ...]) -> tuple[int, ...]:
        out = self.base.sizes_for(depth, sizes)
        if depth != self.deep:
            return out
        # choose() goes deep only for one request: bucket 1 captures the deep graph (when
        # the base drafts there), plus any bucket the base itself assigns this depth
        cap = (lambda b: self.base.depth) if getattr(self.base, "depths", None) is None else (lambda b: self.base.depths.get(b, 0))
        keep = {b for b in out if b != 1 and cap(b) == depth}
        if 1 in sizes and cap(1) >= 1:
            keep.add(1)
        return tuple(sorted(keep))


class CopyHybridProposer:
    """A base proposer, overridden per row by a copy draft when the copy key is long.

    Only single-request rounds are overridden: a mixed batch would need per-row laws,
    and the point-mass copy draft has none. Everything else is delegated to the base.
    """

    def __init__(self, base, context, key: int = 3, min_key: int = 6, horizon: int = 65536):
        self.base = base
        self.context = context
        self.k = base.k
        self.requirements = base.requirements
        self.copy = CopyProposer(context, k=base.k, key=key, min_key=min_key, horizon=horizon)

    _OWN = frozenset({"base", "context", "k", "requirements", "copy"})

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __setattr__(self, name, value):
        # the engine sets flags on the proposer (`score_drafts`): they belong to the base
        if name in self._OWN or "base" not in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self.base, name, value)

    # protocol members must exist on the class itself: runtime_checkable protocols
    # check with getattr_static, which does not see __getattr__ forwarding
    @property
    def feature_cache(self):
        return self.base.feature_cache

    def bind_checkpoint_cache(self, pool) -> None:
        self.base.bind_checkpoint_cache(pool)

    def auxiliary_codec(self):
        return self.base.auxiliary_codec()

    def accepted_prepare(self, requests):
        return self.base.accepted_prepare(requests)

    def feedback_device(self, features, starts, ring_slots, counts, steps, *, norm=None, tokens=None, pages=None) -> None:
        return self.base.feedback_device(features, starts, ring_slots, counts, steps, norm=norm, tokens=tokens, pages=pages)

    def accepted_publish(self, requests, emitted) -> None:
        return self.base.accepted_publish(requests, emitted)

    # ---- lifecycle: the copy index syncs itself in propose() ----
    def ready(self, req) -> bool:
        return self.base.ready(req)

    def ingest_prefill(self, req, ids, start, result) -> None:
        self.base.ingest_prefill(req, ids, start, result)

    def start(self, req, token) -> None:
        self.base.start(req, token)

    def propose(self, requests, pages, inputs, *, graphs, depth=None):
        d = depth if depth is not None else self.k
        draft = None
        if len(requests) == 1:
            self.copy.rounds += 1
            self.copy._report()
            draft = self.copy.draft(requests[0], d)
            seed = getattr(self.base, "seed", None)
            if draft is not None and seed is not None:
                # a copy round fills every column: skip the drafter's steps it would discard
                seed(requests[0], pages, inputs)
                toks = torch.tensor([draft], dtype=torch.int64, device=inputs.tokens.device)
                return Proposal(toks)
        prop = self.base.propose(requests, pages, inputs, graphs=graphs, **({"depth": depth} if depth is not None else {}))
        prop = prop if isinstance(prop, Proposal) else Proposal(prop)
        if draft is None:
            return prop
        toks = torch.tensor([draft], dtype=torch.int64, device=prop.tokens.device)
        return Proposal(toks)

    def accepted_batch(self, requests, emitted, features) -> None:
        self.base.accepted_batch(requests, emitted, features)

    def prepare_release(self, req, snapshot) -> None:
        self.copy.release(req)
        self.base.prepare_release(req, snapshot)

    def release(self, req) -> None:
        self.copy.release(req)
        self.base.release(req)

    def capture_graphs(self, log=None, depths=None) -> None:
        self.base.capture_graphs(log=log) if depths is None else self.base.capture_graphs(log=log, depths=depths)
