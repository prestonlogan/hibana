"""The acceptance rules (exact, relaxed, sampled) and what follows a decision: a library a round calls.

Host half only; `engine/accept_graphs.py` is the captured one. Rows are [batch, width]: a request's pending token, then
its drafts, so row j holds the target's distribution for draft j.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hibana.engine import sampling_rng
from hibana.engine.rejection import distribution, verify_batch, verify_rows


@dataclass
class Decision:
    drafts: list[list[int]]
    targets: list[list[int]]  # the target's token per row; a sampled request realizes only its correction (-1 elsewhere)
    accepted: list[int]
    relaxed: list[list[int]]  # 1 where a draft was accepted without being the target's choice


def relaxed_matches(reqs, logits: torch.Tensor, y: torch.Tensor, staging: torch.Tensor) -> torch.Tensor | None:
    """[b, k] bool: draft y[i, j] within its request's top-k and logit margin of the argmax of logits[i * (k + 1) + j].
    None when no request asks for it. `staging`: pinned float32 [2, >= b]."""
    if not any(r.params.relaxed for r in reqs):
        return None
    from hibana.kernels.relaxed_rank import rank_gap
    b, k = y.shape
    for i, r in enumerate(reqs):
        if r.params.relaxed:
            staging[0, i], staging[1, i] = float(r.params.accept_top_k), float(r.params.accept_margin)
        else:
            staging[0, i], staging[1, i] = 0.0, -1.0
    top_k, margin = staging[:, :b].to(y.device, non_blocking=True)
    cells = torch.arange(b * (k + 1), device=y.device).view(b, k + 1)[:, :k]
    above, gap = (t.view(b, k) for t in rank_gap(logits, cells.reshape(-1), y.reshape(-1)))
    return (above < top_k.unsqueeze(1)) & (gap <= margin.unsqueeze(1))


def decide_greedy(y: torch.Tensor, z: torch.Tensor, relaxed: torch.Tensor | None, waiting) -> Decision:
    """z [b, k + 1]: the target's argmax rows. One download; `waiting()` runs right before the host blocks on it."""
    k = y.shape[1]
    exact = y == z[:, :k]
    prefix = torch.cumprod((exact if relaxed is None else exact | relaxed).int(), dim=1)
    flags = prefix.bool() & ~exact
    packed = torch.cat([y, z, prefix.sum(1, keepdim=True).to(y.dtype), flags.to(y.dtype)], dim=1)
    waiting()
    packed = packed.tolist()
    return Decision([r[:k] for r in packed], [r[k:2 * k + 1] for r in packed], [r[2 * k + 1] for r in packed],
                    [r[2 * k + 2:] for r in packed])


def decide_sampled(reqs, proposal, logits: torch.Tensor, ids: torch.Tensor | None = None) -> Decision:
    """logits [b, k + 1, V], for a batch with a sampled request: rejection sampling against each draft's own law, the
    whole batch on each row's candidates, or row by row when a law is dense or wider than them. One download.

    `ids` [b, k + 1, V], ascending: the token each logit is of, when they are a shortlist's; the last column is at -inf
    and stands for every token outside it."""
    drafts, q, support = proposal.tokens, proposal.probabilities, proposal.support
    y, (b, k) = drafts, drafts.shape
    if ids is not None:  # tokens become columns until the end
        y = _columns(ids[:, :k], y.unsqueeze(-1)).squeeze(-1)
        support = None if support is None else _columns(ids[:, :k], support)
    batched = None
    if (q is None) == (support is None):  # point masses, or a sparse law on its support
        rng = [[r.rng_seed, o] for r, o in zip(reqs, sampling_rng.offsets(reqs, sampling_rng.VERIFY))]
        batched = verify_batch(y, logits, [r.params for r in reqs], [r.generator for r in reqs], q, support, rng=rng)
    if batched is not None:
        accepted, correction, flags, argmax = batched
        targets = torch.full((b, k + 1), -1, dtype=y.dtype, device=y.device).scatter_(1, accepted.view(-1, 1), correction.view(-1, 1))
        if argmax is not None:  # greedy requests in the batch keep every argmax, for traces
            greedy = torch.tensor([r.params.greedy for r in reqs], device=y.device).view(-1, 1)
            targets = torch.where(greedy, argmax.to(y.dtype), targets)
    else:
        rows = [_decide_row(r, y[i], logits[i], q[i] if q is not None else None, support[i] if support is not None else None)
                for i, r in enumerate(reqs)]
        accepted, targets, flags = (torch.stack(column) for column in zip(*rows))
    if ids is not None:
        targets = torch.where(targets < 0, targets, ids.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1))
    packed = torch.cat([drafts, accepted.view(-1, 1).to(y.dtype), targets.to(y.dtype), flags.to(y.dtype)], dim=1).tolist()
    return Decision([r[:k] for r in packed], [r[k + 1:2 * k + 2] for r in packed], [r[k] for r in packed],
                    [r[2 * k + 2:] for r in packed])


def _columns(ids: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Where each row's `tokens` are in its ascending `ids`; the last column for one that is not there."""
    at = torch.searchsorted(ids.contiguous(), tokens.contiguous().to(ids.dtype)).clamp_max(ids.shape[-1] - 1)
    return torch.where(ids.gather(-1, at) == tokens, at, ids.shape[-1] - 1)


def _decide_row(req, y, logits, q, support):
    k = y.shape[0]
    if req.params.greedy:
        z = logits.argmax(-1)
        match = (y == z[:k]).to(torch.int64)
        return torch.cumprod(match, dim=0).sum(), z, torch.zeros_like(match)
    accepted, correction, flags = verify_rows(y, distribution(logits, req.params), q, support, req.generator,
                                              soft_scale=req.params.soft_scale, gate=req.params.soft_gate)
    targets = torch.full((k + 1,), -1, dtype=y.dtype, device=y.device)
    return accepted, targets.index_put_((accepted.reshape(1),), correction.reshape(1).to(y.dtype)), flags.to(torch.int64)


def emitted(reqs, decision: Decision) -> list[list[int]]:
    """Each request's visible tokens: its accepted drafts and the target's next one, cut at its budget and first stop."""
    outputs = []
    for r, y, z, a in zip(reqs, decision.drafts, decision.targets, decision.accepted):
        tokens = (y[:a] + [z[a]])[:r.params.max_new_tokens - len(r.output_ids)]
        if not r.params.ignore_eos:
            stops = r.params.stop_token_ids or ()
            stop = next((j for j, tok in enumerate(tokens) if tok in stops), None)
            tokens = tokens if stop is None else tokens[:stop + 1]
        assert tokens and not r.finished
        outputs.append(tokens)
    return outputs


def confidence_rows(reqs, confidence):
    """The draft's (top-1 probability, margin) per position on the host, when a request records its rounds."""
    if confidence is None or not any(r.trace_rounds is not None for r in reqs):
        return None
    return confidence.float().tolist()


def publish(owner, reqs, decision: Decision, outputs, logprobs, *, sampled: bool, confidence=None) -> None:
    """Push the committed tokens and count them on the requests, the round (`owner`) and its depth policy; append trace
    records."""
    conf = confidence_rows(reqs, confidence)
    observe = getattr(getattr(owner, "depth_policy", None), "observe", None)
    for i, (r, tokens) in enumerate(zip(reqs, outputs)):
        y, z, a, flags = decision.drafts[i], decision.targets[i], decision.accepted[i], decision.relaxed[i]
        if r.trace_rounds is not None:
            record = {"a": a, "y": y, "z": None if sampled and not r.params.greedy else z, "c": z[a]}
            if any(flags):
                record["rx"] = [j for j, f in enumerate(flags[:len(tokens)]) if f]
            if conf is not None:
                record["p1"], record["m"] = [round(c[0], 5) for c in conf[i]], [round(c[1], 5) for c in conf[i]]
            r.trace_rounds.append(record)
        for j, tok in enumerate(tokens):
            r.push(int(tok), logprobs[i][j] if logprobs[i] else None)
        if observe is not None:
            observe(r, len(y), a)
        relaxed = min(sum(flags), len(tokens))  # a stop can cut accepted tokens
        owner.proposed += len(y)
        owner.accepted += a
        owner.emitted += len(tokens)
        owner.relaxed_accepts += relaxed
        r.spec_rounds += 1
        r.spec_proposed += len(y)
        r.spec_accepted += a
        r.spec_emitted += len(tokens)
        r.spec_relaxed += relaxed
