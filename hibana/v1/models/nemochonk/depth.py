"""How many drafts a round verifies."""

from __future__ import annotations

from hibana.engine import graph_set
from hibana.engine.config import current
from hibana.engine.depth import parse_depths
from hibana.engine.graphs import capture_sizes

DEPTHS = {1: 3, 2: 2, 3: 2}  # by batch; 1 above these
COPY_DEPTH = 8  # a single request repeating its own text
LONG_CONTEXT, LONG_DEPTH = 8192, 2  # tokens past which the drafter's attention costs more, and the most drafts there


class Depths:
    def __init__(self, max_batch: int, k: int, copy_key):
        """`copy_key(request, depth)`: whether a copy of that many tokens is pending."""
        if k < COPY_DEPTH:
            raise ValueError(f"the nemochonk engine verifies copies of {COPY_DEPTH} tokens: set HIBANA_SPEC to {COPY_DEPTH}")
        sizes = tuple(sorted({b for b in range(1, 9) if b <= max_batch} | set(capture_sizes(max_batch))))
        given = parse_depths(current().spec_depths, sizes, k)
        self.depths = given.depths if given is not None else {b: DEPTHS.get(b, 1) for b in sizes}  # batch -> depth
        self.sizes, self.copy_key = sizes, copy_key
        self.depth = self.depths[1]

    def choose(self, requests) -> int:
        if len(requests) == 1 and self.copy_key(requests[0], COPY_DEPTH):
            return COPY_DEPTH
        depth = self.depths[graph_set.pick(self.sizes, len(requests))]
        return min(depth, LONG_DEPTH) if any(r.context_len > LONG_CONTEXT for r in requests) else depth

    def verified(self) -> dict[int, tuple[int, ...]]:
        """Every depth a round may verify, with its batch sizes. A single request's draft may stop at any depth."""
        pairs = {(d, 1) for d in range(1, self.depths[1] + 1)} | {(COPY_DEPTH, 1)}
        pairs |= {(d, b) for b, depth in self.depths.items() for d in (depth, min(depth, LONG_DEPTH)) if d}
        return {d: tuple(sorted(b for e, b in pairs if e == d)) for d in sorted({d for d, _ in pairs})}
