"""Draft depth policies: how many drafted tokens a round verifies.

`SpecDecoder` asks its policy once per round; the answer must be one of the
depths whose verify graphs were captured (`SpecDecoder.verify_depths`).
`FixedDepth` is the served behavior: the proposer's k every round.
`BatchDepth` chooses by the batch bucket: the throughput profile verifies
shallower blocks, or none (depth 0: plain decode), when many requests share a
round. `AcceptanceDepth` (HIBANA_SPEC_STEP_COST) drafts each request as deep as its recent acceptance pays for.
`RowBudget` (HIBANA_SPEC_POLICY=budget, DFlash2 in `fast` and `throughput`) verifies the drafts whose scores pay for
their measured cost.
"""

from __future__ import annotations

import math
from collections import Counter

import torch

from hibana.engine import graph_set
from hibana.kernels.w3 import MAX_ROWS


class FixedDepth:
    depths = None  # one depth at every batch size (`BatchDepth.depths` maps bucket -> depth)

    def __init__(self, depth: int):
        if type(depth) is not int or depth < 1:
            raise ValueError("draft depth must be a positive integer")
        self.depth = depth

    def choose(self, requests) -> int:
        return self.depth

    def sizes_for(self, depth: int, sizes: tuple[int, ...]) -> tuple[int, ...]:
        """The batch buckets that verify at `depth`: all of them (benchmarks switch the depth at run time)."""
        return sizes


class BatchDepth:
    """The depth of the smallest batch bucket that holds the batch; 0 runs the batch as plain decode."""

    def __init__(self, depths: dict[int, int], k: int):
        if not depths or any(type(d) is not int or not 0 <= d <= k for d in depths.values()):
            raise ValueError(f"depths per batch bucket must be in [0, {k}]")
        self.depths = dict(sorted(depths.items()))
        self.sizes = tuple(self.depths)
        self.depth = self.depths[self.sizes[0]]  # the depth a single request verifies

    def choose(self, requests) -> int:
        return self.depths[graph_set.pick(self.sizes, len(requests))]

    def sizes_for(self, depth: int, sizes: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(b for b in sizes if self.depths.get(b) == depth)

    @property
    def verify_depths(self) -> tuple[int, ...]:
        return tuple(sorted({d for d in self.depths.values() if d}))


def parse_depths(text: str | None, sizes: tuple[int, ...], k: int) -> BatchDepth | None:
    """`HIBANA_SPEC_DEPTHS` as "BUCKET:DEPTH,..." (e.g. "8:1,16:0"); buckets not named verify the proposer's k.
    None when unset or when every bucket keeps k."""
    if not text:
        return None
    depths = dict.fromkeys(sizes, k)
    for item in text.split(","):
        bucket, sep, depth = item.strip().partition(":")
        if not sep or not bucket.strip().isdigit() or not depth.strip().isdigit():
            raise ValueError(f"HIBANA_SPEC_DEPTHS must be BUCKET:DEPTH pairs, got {text!r}")
        if int(bucket) not in depths:
            raise ValueError(f"HIBANA_SPEC_DEPTHS bucket {bucket} is not a captured batch size {sizes}")
        depths[int(bucket)] = int(depth)
    if all(d == k for d in depths.values()):
        return None
    return BatchDepth(depths, k)



class AcceptanceDepth:
    """Adaptive depth: each request drafts as deep as its own recent acceptance pays for.

    Per request, a moving average (weight `alpha` per round) of the drafted tokens accepted per position tested, q.
    With a draft accepted position by position at rate q, a round of depth d emits (1 - q^(d+1)) / (1 - q) tokens on
    average and costs 1 + step_cost * (d - 1) depth-1 rounds (one more draft step and verify row each; Flash-Next on
    one Spark: 31.5 ms at depth 1, about 4.3 ms per token more, so step_cost 0.14). The request's depth maximizes their
    ratio up to the base policy's depth for the batch, and a batch verifies the deepest depth any of its requests
    wants. Code and math then draft deep and prose or multilingual text shallow, where any fixed depth loses one or the
    other. Batches above `ADAPTIVE_BATCH` requests verify the bucket's depth: one of so many requests nearly always wants
    the cap, and graphs at every depth of the wide buckets would cost the throughput profile its spare memory (on one
    Spark under 1 GiB was left, and the memory guard stopped the server at 64 requests). The choice is made before drafting from what the host already has, so drafting is not held up, and every
    rank of a tensor-parallel pair makes the same one."""

    ADAPTIVE_BATCH = 4
    OVERHEAD_ALPHA = 0.15
    DELTA_WARM_ALPHA = 0.30
    DELTA_ALPHA = 0.08
    DELTA_MIN_FRAC = -0.20
    DELTA_MAX_FRAC = 0.25

    def __init__(self, base, step_cost: float, alpha: float = 0.1, prior: float = 0.8, adaptive_batch: int | None = None):
        if step_cost <= 0:
            raise ValueError("HIBANA_SPEC_STEP_COST must be positive")
        if adaptive_batch is not None and adaptive_batch < 1:
            raise ValueError("HIBANA_SPEC_ADAPTIVE_BATCH must be a positive integer")
        self.base, self.step_cost, self.alpha, self.prior = base, step_cost, alpha, prior
        self.adaptive_batch = self.ADAPTIVE_BATCH if adaptive_batch is None else adaptive_batch
        self.sizes: tuple[int, ...] = tuple(getattr(base, "sizes", ()))
        self.costs: dict[tuple[int, int], float] = {}  # (bucket, depth) -> measured startup draft+verify ms
        self.overhead: dict[tuple[int, bool], float] = {}  # (bucket, sampled) -> shared online EMA shift vs startup
        self.depth_delta: dict[tuple[int, int, bool], float] = {}  # (bucket, depth, sampled) -> zero-mean residual ms
        self._obs: Counter = Counter()  # (bucket, depth, sampled) -> online observation count
        self.chosen: Counter = Counter()

    @property
    def depth(self) -> int:
        return self.base.depth

    @property
    def depths(self):
        return self.base.depths

    def wanted(self, request, cap: int) -> int:
        accepted, tested = getattr(request, "spec_rate", None) or (self.prior, 1.0)
        q = min(accepted / tested, 0.999)
        return max(range(1, cap + 1), key=lambda d: (1 - q ** (d + 1)) / (1 - q) / (1 + self.step_cost * (d - 1)))

    def reset_online(self) -> None:
        """Clear online round-time state (e.g., after Executor.warmup()) while keeping startup graph costs."""
        self.overhead.clear()
        self.depth_delta.clear()
        self._obs.clear()
        self.chosen.clear()

    def _round_cost(self, bucket: int, depth: int, sampled: bool) -> float:
        base = self.costs[bucket, depth]
        est = base + self.overhead.get((bucket, sampled), 0.0) + self.depth_delta.get((bucket, depth, sampled), 0.0)
        return max(0.5 * base, est, 1e-6)

    def _effective_cost(self, bucket: int, depth: int, cap: int, sampled: bool) -> float:
        """Round cost for depth selection, enforcing a convex d=1 floor on single-stream buckets.

        At batch=1, uncorrelated random tokens during startup timing make d=1 artificially cheaper than the
        true marginal d=2->d=3 slope, which causes single-stream bursts to cliff-dive straight from d=3 to d=1
        (skipping d=2 and slowing EMA recovery). Bounding cost(1) >= 2*cost(2) - cost(3) restores smooth adaptation.
        """
        c = self._round_cost(bucket, depth, sampled)
        if bucket == 1 and depth == 1 and cap >= 3:
            c2 = self._round_cost(bucket, 2, sampled)
            c3 = self._round_cost(bucket, 3, sampled)
            c = max(c, c2 - max(0.0, c3 - c2))
        return c

    def _expected_tokens(self, request, depth: int) -> float:
        """Unbiased right-censored geometric MLE expected emitted tokens for `request` at `depth`."""
        accepted, tested = getattr(request, "spec_rate", None) or (self.prior, 1.0)
        q = min(max(accepted / tested, 0.01), 0.999)
        return (1.0 - q ** (depth + 1)) / (1.0 - q)

    def choose(self, requests) -> int:
        """Pure, idempotent depth choice (called by both executor and SpecDecoder.prepare)."""
        cap = self.base.choose(requests)
        if not cap or len(requests) > self.adaptive_batch:
            return cap
        if self.costs and self.sizes:
            bucket = graph_set.pick(self.sizes, len(requests))
            if all((bucket, d) in self.costs for d in range(1, cap + 1)):
                sampled = any(not getattr(getattr(r, "params", None), "greedy", True) for r in requests)
                return max(
                    range(1, cap + 1),
                    key=lambda d: sum(self._expected_tokens(r, d) for r in requests) / self._effective_cost(bucket, d, cap, sampled),
                )
        return max(self.wanted(r, cap) for r in requests)

    def observe(self, request, depth: int, accepted: int) -> None:
        """After a round: `accepted` of `depth` drafted tokens; the positions tested are those plus the first rejected."""
        a, t = getattr(request, "spec_rate", None) or (self.prior, 1.0)
        tested = accepted + (accepted < depth)
        request.spec_rate = ((1 - self.alpha) * a + self.alpha * accepted, (1 - self.alpha) * t + self.alpha * tested)

    def observe_round(self, b: int, rows: int, ms: float, tokens: int, *, sampled: bool = False) -> None:
        """Hierarchical online GPU round-time feedback: shared bucket overhead + zero-mean per-depth residual."""
        del tokens
        if not self.costs or not self.sizes or not math.isfinite(ms) or ms <= 0 or b <= 0 or b > self.sizes[-1]:
            return
        bucket = graph_set.pick(self.sizes, b)
        if rows <= 0 or rows % bucket != 0:
            return
        depth = rows // bucket - 1
        base = self.costs.get((bucket, depth))
        if base is None or base <= 0:
            return
        self.chosen[bucket, depth] += 1
        if ms > 4.0 * base:
            return
        key = (bucket, sampled)
        dkey = (bucket, depth, sampled)
        self._obs[dkey] += 1
        if key not in self.overhead:
            self.overhead[key] = max(-0.5 * base, min(1.0 * base, ms - base))
            self.depth_delta.setdefault(dkey, 0.0)
            return
        pred = base + self.overhead[key] + self.depth_delta.get(dkey, 0.0)
        err = max(-0.25 * base, min(0.35 * base, ms - pred))
        self.overhead[key] = max(-0.5 * base, min(2.0 * base, self.overhead[key] + self.OVERHEAD_ALPHA * err))
        rem = max(-0.25 * base, min(0.35 * base, ms - (base + self.overhead[key])))
        a_d = self.DELTA_WARM_ALPHA if self._obs[dkey] <= 3 else self.DELTA_ALPHA
        d_new = (1.0 - a_d) * self.depth_delta.get(dkey, 0.0) + a_d * rem
        self.depth_delta[dkey] = max(self.DELTA_MIN_FRAC * base, min(self.DELTA_MAX_FRAC * base, d_new))
        vis = [k for k in self.depth_delta if k[0] == bucket and k[2] == sampled]
        if len(vis) >= 2:
            mean_d = sum(self.depth_delta[k] for k in vis) / len(vis)
            self.overhead[key] = max(-0.5 * base, min(2.0 * base, self.overhead[key] + mean_d))
            for k in vis:
                k_base = self.costs[k[0], k[1]]
                self.depth_delta[k] = max(
                    self.DELTA_MIN_FRAC * k_base,
                    min(self.DELTA_MAX_FRAC * k_base, self.depth_delta[k] - mean_d),
                )

    def stats(self) -> dict:
        per_bucket = lambda counts: {
            str(b): {str(d): n for (bb, d), n in sorted(counts.items()) if bb == b}
            for b in sorted({b for b, _ in counts})
        }
        return {
            "costs_ms": {f"{b}:{d}": round(v, 2) for (b, d), v in sorted(self.costs.items())},
            "overhead_ms": {f"{b}{':sampled' if s else ''}": round(v, 2) for (b, s), v in sorted(self.overhead.items())},
            "depth_delta_ms": {f"{b}:{d}{':sampled' if s else ''}": round(v, 2) for (b, d, s), v in sorted(self.depth_delta.items())},
            "depths": per_bucket(self.chosen),
        }

    def sizes_for(self, depth: int, sizes: tuple[int, ...]) -> tuple[int, ...]:
        """The batch buckets verifying at `depth`: up to the bucket serving `adaptive_batch` those whose cap reaches it,
        above it those whose cap is it."""
        cap = (lambda b: self.base.depth) if self.base.depths is None else (lambda b: self.base.depths.get(b, 0))
        limit = next((b for b in sizes if b >= self.adaptive_batch), sizes[-1]) if sizes else self.adaptive_batch
        return tuple(b for b in sizes if (cap(b) >= depth if b <= limit else cap(b) == depth))

    @property
    def verify_depths(self) -> tuple[int, ...]:
        caps = self.base.depths or {1: self.base.depth}
        buckets = sorted(caps)
        limit = next((b for b in buckets if b >= self.adaptive_batch), buckets[-1])
        small = max((d for b, d in caps.items() if b <= limit), default=0)
        return tuple(sorted(set(range(1, small + 1)) | {d for d in caps.values() if d}))


def ragged_budgets(sizes, steps: int) -> dict[int, tuple[int, ...]]:
    """The row totals packed verify graphs are captured for, per batch bucket: multiples of the bucket from one row a
    sequence (plain decode) to `steps`, and the 3-bit copies' row limit (w3.MAX_ROWS) where it falls between."""
    out = {}
    for b in sizes:
        rows = {b * m for m in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16) if m <= steps} | {b * steps}
        if b < MAX_ROWS < b * steps:
            rows.add(MAX_ROWS)
        out[b] = tuple(sorted(rows))
    return out


class RowBudget:
    """Adaptive verification for a drafter that scores its drafts (DFlash2, HIBANA_SPEC_POLICY=budget): a round
    verifies the drafted tokens whose expected acceptance pays for their measured cost.

    - Scores: `Proposal.acceptance`, each draft's calibrated probability of acceptance given the drafts before it,
      with a log-odds shift per position learned from the positions the target tested. Request i's draft j is worth
      its survival S_ij = q_i1 ... q_ij: acceptance stops at the first rejection.
    - Cost, per batch bucket and verified rows: the verify graphs timed after capture (`SpecDecoder.measure_costs`),
      plus what they do not cover (drafting the block, acceptance, feedback, longer contexts), a moving mean of each
      round's GPU time beyond its graph.
    - Rule: verify the seats that maximize sum(S) - rate * cost(rows), rate the bucket's measured tokens per ms (each
      round's tokens / cost until one is measured).

    The round verifies packed (`packed_rows`, spec_graphs.RaggedVerifyGraphs): seats go to each request in order of S,
    at the captured row total that maximizes the rule, so a confident request verifies deep and an unsure one shallow.
    One scored round in `EXPLORE` verifies every draft, so deep positions keep being tested.

    Sampled batches verify one depth chosen before drafting (`choose`) from the drafts' survival per position over past
    rounds (accepted / tested; an untested position is not a rejection; greedy and sampled kept apart), so rejection
    sampling stays exact; greedy batches with a constrained request verify every request at the cap. A depth chosen
    from scores reads only the drafts before each position. Until the costs are measured every round verifies the cap."""

    depths = None
    EXPLORE = 16

    verify_depths = ()  # packed graphs hold every depth

    def __init__(self, cap: int, sizes, *, packed_rows: dict[int, tuple[int, ...]], caps: dict[int, int] | None = None,
                 keep: float = 0.999, prior: float = 0.8, prior_weight: float = 4.0):
        self.depth = cap
        self.steps = cap + 1
        self.sizes = tuple(sizes)
        self.caps = {b: max(1, min(cap, (caps or {}).get(b, cap))) for b in self.sizes}  # a ceiling per bucket (HIBANA_SPEC_DEPTHS)
        self.budgets = packed_rows  # bucket -> captured row totals
        self.candidates = tuple(range(1, cap + 1))
        self.keep = keep
        self.costs: dict[tuple[int, int], float] = {}  # (bucket, rows) -> ms of the verify graph
        self.overhead: dict[tuple[int, bool], float] = {}  # (bucket, sampled) -> ms a round takes beyond its verify graph
        self._fit: dict[tuple[int, bool], tuple[float, float]] = {}
        self.rate: dict[tuple[int, bool], float] = {}  # (bucket, sampled) -> achieved tokens per ms
        self.survival = {s: ([prior * prior_weight] * cap, [prior_weight] * cap) for s in (False, True)}
        self.shift = [0.0] * cap
        self.chosen: Counter = Counter()  # (bucket, depth) -> one-depth rounds (sampled or constrained) at that depth
        self.chosen_rows: Counter = Counter()  # (bucket, rows) -> scored rounds that verified that many rows
        self._scored = 0
        self._round = None  # the last scored round's {id(request): its positions' probabilities}

    def rows(self, bucket: int, b: int, depth: int) -> int:
        """The rows a round of b requests at `depth` verifies in a graph of `bucket`."""
        needed = b * (depth + 1) + bucket - b  # the bucket's padded sequences take a row each
        return next(r for r in self.budgets[bucket] if r >= needed)

    # A saving smaller than this (ms, or this share of the full round) is within the timed graphs' noise: where fewer rows
    # barely shorten the round, verifying fewer drafts would lose accepted tokens for no shorter round
    NOISE_MS, NOISE_SHARE = 1.0, 0.03

    def cost(self, bucket: int, rows: int, sampled: bool = False) -> float:
        """Expected ms of a round: the verify graph and the fitted rest. Rows saving less than the noise floor against
        the bucket's full verification cost as much as it, so the rule verifies every draft where rows are free."""
        rest = self.overhead.get((bucket, sampled), 0.0)
        full = self.costs.get((bucket, self.full_rows(bucket)))
        own = self.costs[bucket, rows]
        if full is not None and full - own < max(self.NOISE_MS, self.NOISE_SHARE * (full + rest)):
            own = max(own, full)
        return own + rest

    def full_rows(self, bucket: int) -> int:
        """The rows a bucket's full verification takes: every request at the cap."""
        return self.rows(bucket, bucket, self.caps[bucket])

    def expected_tokens(self, depth: int, sampled: bool = False) -> float:
        """Tokens a request emits per round at `depth` from past rounds: 1 + sum_{j<=depth} P(at least j accepted)."""
        accepted, tested = self.survival[sampled]
        tokens, survive = 1.0, 1.0
        for j in range(depth):
            survive *= accepted[j] / tested[j]
            tokens += survive
        return tokens

    def choose(self, requests) -> int:
        """Before drafting: the depth to draft. A greedy batch drafts to the bucket's cap, scored and allotted
        after; a sampled one verifies one depth from past rounds. Idempotent: the executor asks
        too (a depth of 0 would decode plainly; this policy never returns one)."""
        self._round = None
        b = len(requests)
        bucket = graph_set.pick(self.sizes, b)
        cap = self.caps[bucket]
        if not self.costs or all(r.params.greedy for r in requests):
            return cap
        return max((d for d in self.candidates if d <= cap), key=lambda d: b * self.expected_tokens(d, True)
                   / self.cost(bucket, self.rows(bucket, b, d), True))

    def allot(self, requests, acceptance, depth: int) -> tuple[list[int], int]:
        """After drafting `depth`: each request's limit and the rows the round verifies (acceptance None: every request
        at `depth`, as for sampled or constrained batches)."""
        b = len(requests)
        bucket = graph_set.pick(self.sizes, b)
        depth = min(depth, self.caps[bucket])
        if acceptance is None or not self.costs:
            if acceptance is None:
                self.chosen[bucket, depth] += 1
            return [depth] * b, self.rows(bucket, b, depth)
        shift = torch.tensor(self.shift[:depth], device=acceptance.device)
        q = torch.sigmoid(torch.logit(acceptance[:, :depth].float().clamp(1e-6, 1 - 1e-6)) + shift)
        rows_q = q.tolist()  # one wait for the draft
        self._round = {id(r): row for r, row in zip(requests, rows_q)}
        self._scored += 1
        if self._scored % self.EXPLORE == 0:
            return [depth] * b, self.rows(bucket, b, depth)
        rate = self.rate.get((bucket, False))
        value = lambda tokens, rows: tokens / self.cost(bucket, rows) if rate is None else tokens - rate * self.cost(bucket, rows)  # noqa: E731
        survival = []
        for row in rows_q:
            run, out = 1.0, []
            for p in row:
                run *= p
                out.append(run)
            survival.append(out)
        gains = sorted(((g, -j, i) for i, out in enumerate(survival) for j, g in enumerate(out)), reverse=True)
        prefix = [0.0]  # within a request values never increase: ties keep positions in order
        for g, _, _ in gains:
            prefix.append(prefix[-1] + g)
        best, best_value = None, None
        for rows in self.budgets[bucket]:
            if rows < bucket:
                continue
            extra = min(rows - bucket, len(gains))
            v = value(b + prefix[extra], rows)  # the draft is spent: verify rows only
            if best_value is None or v > best_value:
                best, best_value = (rows, extra), v
        rows, extra = best
        self.chosen_rows[bucket, rows] += 1
        limits = [0] * b
        for _, _, i in gains[:extra]:
            limits[i] += 1
        return limits, rows

    def stats(self) -> dict:
        """What the policy measured while serving."""
        label = lambda b, s: f"{b}{':sampled' if s else ''}"  # noqa: E731
        per_bucket = lambda counts: {str(b): {str(v): n for (bb, v), n in sorted(counts.items()) if bb == b}  # noqa: E731
                                     for b in sorted({b for b, _ in counts})}
        return {"acceptance": [round(a / t, 3) for a, t in zip(*self.survival[False])],
                "sampled_acceptance": [round(a / t, 3) for a, t in zip(*self.survival[True])],
                "shift": [round(v, 2) for v in self.shift],
                "tokens_per_ms": {label(b, s): round(v, 3) for (b, s), v in self.rate.items()},
                "overhead_ms": {label(b, s): round(v, 3) for (b, s), v in self.overhead.items()},
                "depths": per_bucket(self.chosen), "rows": per_bucket(self.chosen_rows)}

    def observe(self, request, depth: int, accepted: int, rate: float = 0.02, limit: float = 4.0) -> None:
        """A request's round: `accepted` of its `depth` drafts; it tested positions up to the first rejected."""
        sampled = request is not None and not request.params.greedy
        acc, tested = self.survival[sampled]
        for j in range(len(tested)):
            acc[j] *= self.keep
            tested[j] *= self.keep
        for j in range(min(accepted + 1, depth, len(tested))):
            tested[j] += 1
            if accepted > j:
                acc[j] += 1
        row = self._round.pop(id(request), None) if self._round is not None else None
        if row is None:
            return
        for j in range(min(accepted + 1, depth, len(row))):
            outcome = 1.0 if accepted > j else 0.0
            self.shift[j] = max(-limit, min(limit, self.shift[j] + rate * (outcome - row[j])))

    def observe_round(self, batch: int, rows: int, ms: float, tokens: int | None = None, *, sampled: bool = False,
                      keep: float = 0.95, weight: float = 0.05) -> None:
        """A finished round's GPU time (events, read once the round completed), its rows and tokens: the bucket's rate
        and the time beyond its verify graph, a moving mean (rows follow the drafts' scores, so the round time cannot
        tell a cost per row from a cost per token; the timed graphs carry the rows)."""
        bucket = graph_set.pick(self.sizes, batch)
        key = (bucket, sampled)
        if tokens is not None and ms > 0:
            previous = self.rate.get(key)
            self.rate[key] = tokens / ms if previous is None else (1 - weight) * previous + weight * tokens / ms
        if (bucket, rows) not in self.costs:
            return
        n, total = (keep * v for v in self._fit.get(key, (0.0, 0.0)))
        self._fit[key] = (n + 1, total + ms - self.costs[bucket, rows])
        self.overhead[key] = self._fit[key][1] / self._fit[key][0]
