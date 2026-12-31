"""Exact speculative rejection, independent of draft architecture and kernels.

q is the *realized conditional proposal law*, after selector corrections
and draft sampling transforms. It is never reconstructed from uncorrected logits.
None denotes deterministic proposals (point masses at the proposed tokens).
"""
from dataclasses import dataclass

import math

import torch

from hibana.engine.sampler import SamplingParams


class DraftColumns:
    """Host copies of a sequential draft's columns, each readable once the step that drafted it ends.

    A consumer that needs the drafted tokens on the host (Flash-Next's PLE rows) reads column j while
    step j + 1 still runs, instead of waiting for the whole block. `host` is pinned int64
    [k, max_batch], written by a non-blocking copy behind each step, then `events[j]` is recorded."""

    def __init__(self, host: torch.Tensor, events: list, batch: int, on_wait=None):
        self.host, self.events, self.batch, self.on_wait = host, events, batch, on_wait

    def column(self, j: int) -> list[int]:
        if self.on_wait is not None:
            self.on_wait()
        self.events[j].synchronize()
        return self.host[j, :self.batch].tolist()


@dataclass
class Proposal:
    tokens: torch.Tensor  # int64 [B, k]
    probabilities: torch.Tensor | None = None  # FP32 [B, k, V] or sparse support
    support: torch.Tensor | None = None  # int64 [B, k, C], unique per row
    confidence: torch.Tensor | None = None  # FP32 [B, k, 2]: the draft's top-1 probability and top-1 minus top-2 (HIBANA_TRACE_CONFIDENCE only)
    columns: DraftColumns | None = None  # sequential drafts: host copies of tokens' columns as they complete
    # FP32 [B, k]: position j's probability of acceptance once positions < j were accepted (DFlash2's lattice).
    # It reads only the drafts before position j, never y_j, so a depth chosen from it keeps rejection sampling exact.
    acceptance: torch.Tensor | None = None

    def head(self, n: int) -> "Proposal":
        """The first n drafts of every request."""
        cut = lambda t: t[:, :n] if t is not None else None  # noqa: E731
        return Proposal(self.tokens[:, :n], cut(self.probabilities), cut(self.support), cut(self.confidence),
                        self.columns, cut(self.acceptance))


NUCLEUS_CANDIDATES = 1024  # top-p without top-k: candidates ranked before falling back to a full sort


_ROWS: dict = {}  # (kind, values, device) -> device tensor: a batch's per-row parameters, uploaded once


def _rows(kind: str, values: list, device) -> torch.Tensor:
    """A device tensor of per-row parameters, reused while the batch's requests stay the same. An upload from
    pageable memory waits for the work already queued on the stream (the draft or verify graph just replayed), so
    building it each step or round would stall the host behind the GPU."""
    key = (kind, tuple(map(tuple, values)), str(device))
    t = _ROWS.get(key)
    if t is None:
        if len(_ROWS) > 512:
            _ROWS.clear()
        t = _ROWS[key] = torch.tensor(values, device=device)
    return t


def distribution(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """The same target/draft temperature, top-k (ties included), top-p law."""
    row = logits.float()
    if params.greedy:
        return torch.zeros_like(row).scatter_(-1, row.argmax(-1, keepdim=True), 1)
    row = row / params.temperature
    if params.min_p > 0.0:
        thr = row.amax(dim=-1, keepdim=True) + math.log(params.min_p)
        row = row.masked_fill(row < thr, float("-inf"))
    top_k = params.top_k if 0 < params.top_k < row.shape[-1] else 0
    if top_k:
        kth = row.topk(top_k, dim=-1).values[..., -1:]
        row = row.masked_fill(row < kth, float('-inf'))
    probs = row.softmax(-1)
    if params.top_p < 1:
        probs = _nucleus(probs, params.top_p, top_k)
    return probs


def _nucleus(probs: torch.Tensor, top_p: float, top_k: int) -> torch.Tensor:
    """Keep the smallest descending-probability prefix reaching top_p.

    A full sort of the vocabulary costs about 6 ms per 16-row verification on
    the GB10. Rank only the leading candidates (top-k plus room for ties, or
    NUCLEUS_CANDIDATES): when no row keeps its last candidate, every token
    outside them comes later in the full order and is dropped too, so the
    result equals the full sort's (up to the order of exactly equal
    probabilities, which a sort leaves unspecified as well). Otherwise, one
    host check away, the full sort decides."""
    candidates = min(probs.shape[-1], top_k + 64 if top_k else NUCLEUS_CANDIDATES)
    if candidates < probs.shape[-1]:
        ordered, indices = probs.topk(candidates, dim=-1)
        keep = ordered.cumsum(-1) - ordered < top_p
        if not bool(keep[..., -1].any()):
            ordered = ordered.masked_fill(~keep, 0)
            out = torch.zeros_like(probs).scatter(-1, indices, ordered)
            return out / out.sum(-1, keepdim=True)
    ordered, indices = probs.sort(dim=-1, descending=True)
    keep = ordered.cumsum(-1) - ordered < top_p
    ordered = ordered.masked_fill(~keep, 0)
    probs = torch.zeros_like(probs).scatter(-1, indices, ordered)
    return probs / probs.sum(-1, keepdim=True)


def corrected_distribution(p, q):
    """Law at a rejection: max(p-q, 0), normalized. No epsilon mass added. A residual with no mass only comes from
    rounding (e.g. p and q point masses on one token, p_y a few ulp under q_y): the correction is then drawn from p."""
    residual = (p - q).clamp_min(0)
    mass = residual.sum(-1, keepdim=True)
    return torch.where(mass > 0, residual / mass, p)


def verify_row(tokens, p, q, support, generator):
    """Return accepted draft count and one correction/bonus token.

    Only the accepted prefix consumes target random draws. Python control and
    scalar transfers make this an explicit reference path for sampled requests.
    Greedy serving uses the vectorized path.
    """
    for j in range(len(tokens)):
        token = int(tokens[j])
        if q is None:
            # Drawing from p and matching a deterministic draft is equivalent
            # to acceptance p[y], followed by p with y removed on rejection.
            sampled = int(torch.multinomial(p[j], 1, generator=generator))
            if sampled != token:
                return j, sampled
            continue
        row = q[j]
        if support is not None:
            row = torch.zeros_like(p[j]).scatter(0, support[j], row)
        q_y = row[token]
        if not torch.isfinite(q_y) or q_y <= 0:
            raise ValueError('proposed token must have positive finite conditional probability')
        threshold = (p[j, token] / q_y).clamp_max(1)
        if torch.rand((), device=p.device, generator=generator) >= threshold:
            residual = corrected_distribution(p[j], row)
            return j, int(torch.multinomial(residual, 1, generator=generator))
    return len(tokens), int(torch.multinomial(p[-1], 1, generator=generator))


def soft_gated(p_y, law, gate):
    """Which drafts pass a sampled request's soft gate (top_k, margin), or None for no gate: the law (`law`, a row's
    target law on its candidates or the vocabulary, last dim) ranks the draft within its top top_k and
    log max(law) - log p_y <= margin, with p_y > 0. Ties with the draft do not count against its rank."""
    if gate is None:
        return None
    rank = (law > p_y.unsqueeze(-1)).sum(-1)
    gap = law.amax(-1).log() - p_y.log()
    return (p_y > 0) & (rank < gate[0]) & (gap <= gate[1])


def verify_rows(tokens, p, q, support, generator, soft_scale: float = 1.0, gate=None):
    """Vectorized rejection sampling for one request without host syncs.

    Same acceptance rule as `verify_row` (accept y_j with probability
    min(1, p_j[y_j] / q_j[y_j]), then sample the residual max(p-q, 0) at the
    first rejection or the bonus from p_k after k acceptances) but the k
    uniform draws are taken at once and the correction/bonus comes from one
    categorical draw over the selected law, so the request's generator is
    consumed identically whatever the outcome. Returns device scalars
    (accepted count, correction token) for the caller to download in one
    batch. Unlike `verify_row` this path is not bit-identical to the
    sequential reference for a fixed seed; it is equal in distribution.

    With `soft_scale` = e^-s < 1 (SamplingParams.accept_soft s > 0) a drafted
    token is also accepted when u * e^-s * q_j[y_j] < p_j[y_j]; with `gate`
    (top_k, margin; SamplingParams.soft_gate) only a draft `soft_gated` passes
    gets that test. The correction at the first position failing both tests is
    the residual max(p-q, 0). The third result marks accepted positions that
    only the relaxed rule accepted ([k] bool)."""
    k = tokens.shape[0]
    idx = torch.arange(k, device=p.device)
    if q is None:  # deterministic draft: acceptance p[y], residual p without y
        q_rows = torch.zeros_like(p[:k]).scatter(1, tokens[:, None], 1.0)
    else:
        q_rows = q
        if support is not None:
            q_rows = torch.zeros_like(p[:k]).scatter(1, support, q)
    q_y = q_rows[idx, tokens]
    p_y = p[idx, tokens]
    threshold = (p_y / q_y.clamp_min(1e-30)).clamp_max(1)
    threshold = torch.where(q_y > 0, threshold, torch.zeros_like(threshold))
    u = torch.rand(k, device=p.device, generator=generator)
    exact = u < threshold
    ok = exact
    if soft_scale < 1:
        boosted = (q_y > 0) & (u * soft_scale * q_y < p_y)  # a draft its law never gives: rejected
        gated = soft_gated(p_y, p[:k], gate)
        ok = exact | (boosted if gated is None else boosted & gated)
    prefix = torch.cumprod(ok.to(torch.int64), dim=0)
    accepted = prefix.sum()
    residual = corrected_distribution(p[:k], q_rows)
    laws = torch.cat([residual, p[k:k + 1]], dim=0)  # law at rejection position a, or the bonus law
    law = laws.index_select(0, accepted.reshape(1))
    correction = torch.multinomial(law, 1, generator=generator).reshape(())
    return accepted, correction, prefix.bool() & ~exact


def candidate_laws(logits, params):
    """Each row's `distribution` law on its candidates: (law [B, T, C], token ids [B, T, C]), from one top-k over
    the vocabulary of logits [B, T, V] (top_k plus room for ties, or NUCLEUS_CANDIDATES without top_k).
    None when a sampled row's law does not fit its candidates (ties of the k-th value past them, a nucleus
    wider than them, or no truncation at all). Greedy rows are not checked; their law is not used."""
    b, t, v = logits.shape
    dev = logits.device
    top_k = [p.top_k if 0 < p.top_k < v else 0 for p in params]
    sampled = [not p.greedy for p in params]
    if any(s and p.min_p <= 0.0 and not tk and p.top_p >= 1 for s, p, tk in zip(sampled, params, top_k)) and v > NUCLEUS_CANDIDATES:
        return None  # a completely untruncated law falls back to exact full distribution
    # Exact 1-pass CUDA min_p collector when all sampled rows are pure min_p (top_k=0, top_p>=1):
    # avoids full-vocab topk(1024) and shrinks verify_batch candidate width 8x (1024 -> 128)!
    if (logits.is_cuda and logits.dtype == torch.bfloat16 and (v % 8 == 0)
            and any(sampled) and all((not s) or (p.min_p > 0.0 and p.top_p >= 1.0)
                                     for s, p, tk in zip(sampled, params, top_k))):
        from hibana.kernels import nemochonk_ops
        deltas = _rows("minp_d", [[max(p.temperature, 1e-6) * math.log(p.min_p) if s else 0.0]
                                  for p, s in zip(params, sampled)], dev).expand(b, t).reshape(-1).contiguous()
        vals, ids, cnt = nemochonk_ops.minp_candidates(logits.reshape(b * t, v), deltas)
        if int(cnt.amax().item()) <= 128:
            cand_v = vals.view(b, t, 128)
            cand_i = ids.view(b, t, 128)
            temps = _rows("minp_t", [[max(p.temperature, 1e-6)] for p in params], dev).view(b, 1, 1)
            cand_v = cand_v / temps
            if any(tk > 0 for tk in top_k):
                cand_v, order = cand_v.sort(dim=-1, descending=True)
                cand_i = cand_i.gather(-1, order)
                has_k = _rows("has_k", [[float(tk > 0)] for tk in top_k], dev).view(b, 1, 1) > 0
                k_idx = _rows("k_idx", [[min(max(tk - 1, 0), 127)] for tk in top_k], dev).long().view(b, 1, 1).expand(b, t, 1)
                kth = cand_v.gather(-1, k_idx)
                cand_v = cand_v.masked_fill(has_k & (cand_v < kth), float("-inf"))
            return cand_v.softmax(-1), cand_i
    c = min(v, max(tk + 64 if tk else NUCLEUS_CANDIDATES for tk in top_k))
    values, index = logits.topk(c, dim=-1)  # descending
    # one upload: temperature, top_k - 1, top_p, checked, min_p_log (-inf when min_p == 0)
    rows = _rows("laws_mp", [[max(p.temperature, 1e-6), max(tk - 1, 0), p.top_p, float(s),
                              math.log(p.min_p) if (s and p.min_p > 0.0) else -1e9]
                             for p, tk, s in zip(params, top_k, sampled)], dev).view(b, 1, 5)
    temp, top_p, checked, log_mp = rows[..., 0:1], rows[..., 2:3], rows[..., 3:4] > 0, rows[..., 4:5]
    has_mp = log_mp > -1e8
    cand = values.float() / temp  # the tempered logits `distribution` computes, at the candidates
    mp_thr = cand[..., :1] + log_mp
    mp_keep = ~has_mp | (cand >= mp_thr)
    every_trunc = all(tk > 0 or p.min_p > 0.0 for tk, p in zip(top_k, params))
    if every_trunc:
        has_k = _rows("has_k", [[float(tk > 0)] for tk in top_k], dev).view(b, 1, 1) > 0
        kth = cand.gather(-1, rows[..., 1:2].long().expand(b, t, 1))
        k_keep = ~has_k | (cand >= kth)
        keep = mp_keep & k_keep
        probs = cand.masked_fill(~keep, float('-inf')).softmax(-1)
        nucleus = probs.cumsum(-1) - probs < top_p
        # Exactness guarantee: if any token outside top-c could pass both min_p and top_k, return None for full fallback
        tail_ok = (~has_mp | (cand[..., -1:] >= mp_thr)) & (~has_k | (cand[..., -1:] >= kth))
        bad = tail_ok & checked if c < v else None
    else:
        has_k = _rows("has_k", [[float(tk > 0)] for tk in top_k], dev).view(b, 1, 1) > 0
        kth = cand.gather(-1, rows[..., 1:2].long().expand(b, t, 1))
        keep = mp_keep & (~has_k | (cand >= kth))
        trunc = has_k | has_mp
        full = torch.logsumexp(logits.float() / temp, dim=-1, keepdim=True)
        probs = torch.where(trunc, cand.masked_fill(~keep, float('-inf')).softmax(-1), (cand - full).exp())
        nucleus = probs.cumsum(-1) - probs < top_p
        tail_trunc = trunc & (~has_mp | (cand[..., -1:] >= mp_thr)) & (~has_k | (cand[..., -1:] >= kth))
        bad = ((tail_trunc) | (~trunc & nucleus[..., -1:])) & checked if c < v else None
    nucleus |= top_p >= 1
    if bad is not None and bool(bad.any()):
        return None
    law = probs * (keep & nucleus)
    return law / law.sum(-1, keepdim=True), index


def minp_only(params):
    return all(not p.greedy and not p.relaxed and p.min_p > 0.0 and p.top_k <= 0 and p.top_p >= 1.0
               for p in params)


def compact_argmax(ids: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    # Dense argmax breaks equal BF16 scores in favor of the lowest token id.
    return ids.masked_fill(vals != vals.amax(-1, keepdim=True), torch.iinfo(ids.dtype).max).amin(-1)


def _compact_laws(ids, vals, params, vocab, try_collector):
    """The sampling law over a complete shortlist. Every other vocabulary logit is -inf."""
    r = vals.shape[-1]
    values, order = vals.sort(dim=-1, descending=True)
    ids = ids.gather(-1, order)
    settings = [
        [max(p.temperature, 1e-6) if try_collector or p.greedy else p.temperature,
         min(p.top_k, r) if 0 < p.top_k < vocab else r,
         p.top_p, math.log(p.min_p) if not p.greedy and p.min_p > 0 else -math.inf]
        for p in params
    ]
    rows = _rows("compact_laws", settings, vals.device)[:, None, :]
    tempered = values.float() / rows[..., 0:1]
    kth = tempered.gather(-1, (rows[..., 1:2].long() - 1).expand(*tempered.shape[:-1], 1))
    keep = tempered >= tempered[..., :1] + rows[..., 3:4]
    if try_collector and all(p.greedy or (p.min_p > 0 and p.top_p >= 1.0) for p in params):
        # Match the dense min-p collector when its 128 slots suffice. Its
        # comparison takes place before the temperature division.
        delta = _rows("minp_d", [[t * mp if not p.greedy else 0.0] for p, (t, _, _, mp)
                                 in zip(params, settings)], vals.device)[:, None, :]
        raw = values.float()
        in_minp = raw >= raw[..., :1].clamp_min(-1e30) + delta
        use_collector = (in_minp.sum(-1) <= 128).all()
        keep = torch.where(use_collector, in_minp, keep)
    probs = tempered.masked_fill(~(keep & (tempered >= kth)), float("-inf")).softmax(-1)
    top_p = rows[..., 2:3]
    nucleus = (probs.cumsum(-1) - probs < top_p) | (top_p >= 1.0)
    probs = probs.masked_fill(~nucleus, 0)
    return probs / probs.sum(-1, keepdim=True), ids


def _minp_inputs(tokens, params, generators):
    b, k = tokens.shape
    dev = tokens.device
    deltas = _rows("minp_d", [[max(p.temperature, 1e-6) * math.log(p.min_p)] for p in params], dev)
    deltas = deltas.expand(b, k + 1).reshape(-1).contiguous()
    temps = _rows("minp_t1", [[max(p.temperature, 1e-6)] for p in params], dev).reshape(b).contiguous()
    u = torch.stack([torch.rand(k + 1, device=dev, generator=g) for g in generators])
    return deltas, u, temps


def verify_batch(tokens, logits, params, generators, q=None, support=None, rng=None, *, vocab=None, on_wait=None):
    """Rejection sampling for a sampled batch on each row's candidates.

    tokens [B, k] drafts, logits [B, k + 1, V] (the verify output), one SamplingParams and generator per row, and
    the drafts' law: none (deterministic drafts, MTP: point masses) or q [B, k, W] on support [B, k, W] (DFlash2).
    The same law as `distribution` (`candidate_laws`) and the same rule as `verify_rows` (accept y_j with
    probability min(1, p_j[y_j] / q_j[y_j]); at the first rejection draw from max(p_j - q_j, 0); after k
    acceptances draw the bonus from p_k; relaxed rows also accept y_j when u * e^-accept_soft * q_j[y_j] < p_j[y_j],
    only inside the request's soft gate when it has one (`soft_gated`);
    the residual is positive only where p_j is, so it lives on p_j's candidates), for the whole batch at once and
    on a few dozen candidates instead of the 248K-token vocabulary. Each row draws k + 1 uniforms from its own
    generator (the k acceptance tests, then the correction by inverse CDF), so a row's result does not depend
    on the batch; equal in distribution to `verify_rows`, not seed-for-seed. Greedy rows match the target's
    argmax as the greedy path does.

    With `rng` ([seed, offset] per row, engine/sampling_rng.py) on CUDA, rows that set top_k run in one fused
    kernel (kernels/sampled_verify.py) with Philox uniforms instead of the generators.

    With vocab set, logits may be the compact pair (ids, BF16 values) [B, k + 1, R].

    Returns device tensors (accepted [B], correction [B], relaxed-only flags [B, k], argmax [B, k + 1] or
    None), or None when `candidate_laws` does: the caller then takes the per-row path."""
    b, k = tokens.shape
    compact = isinstance(logits, tuple)
    any_greedy = any(p.greedy for p in params)
    sparse_law = q is None or support is not None
    if compact:
        ids, vals = logits
        dev = vals.device
        if sparse_law and minp_only(params):
            from hibana.kernels import nemochonk_ops

            deltas, u, temps = _minp_inputs(tokens, params, generators)
            acc, corr = nemochonk_ops.minp_verify_compact(vals, ids, deltas, tokens, q, support, u, temps)
            return acc, corr, torch.zeros_like(tokens, dtype=torch.bool), None
        if sparse_law and rng is not None and all(p.greedy or 0 < p.top_k < vocab for p in params):
            c = min(vocab, max((p.top_k for p in params if not p.greedy), default=1) + 64)
            fused = _verify_fused(tokens, logits, params, rng, q, support, candidates=c, on_wait=on_wait)
            if fused is not None:
                return fused
        law, index = _compact_laws(ids, vals, params, vocab, try_collector=sparse_law)
        argmax = compact_argmax(ids, vals) if any_greedy else None
    else:
        dev = logits.device
        v = logits.shape[-1]
        if rng is not None and logits.is_cuda and all(p.greedy or 0 < p.top_k < v for p in params):
            fused = _verify_fused(tokens, logits, params, rng, q, support)
            if fused is not None:
                return fused
        if logits.is_cuda and logits.dtype == torch.bfloat16 and (v % 8 == 0) and minp_only(params):
            from hibana.kernels import nemochonk_ops

            deltas, u, temps = _minp_inputs(tokens, params, generators)
            acc_f, corr_f, ovf = nemochonk_ops.minp_verify(logits, deltas, tokens, q, support, u, temps)
            if int(ovf.item()) == 0:
                return acc_f, corr_f, torch.zeros((b, k), dtype=torch.bool, device=dev), None
        laws = candidate_laws(logits, params)
        if laws is None:
            return None
        law, index = laws
        argmax = logits.argmax(-1) if any_greedy else None
    c = law.shape[-1]
    p_y = (law[:, :k] * (index[:, :k] == tokens.unsqueeze(-1))).sum(-1)
    if q is None:  # point masses: the threshold is p_j[y_j], and q_j at p's candidates is 1 at y_j only
        threshold = p_y
        q_at = None
    elif support is None:
        q_y = q.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        q_at = q.gather(-1, index[:, :k])
    else:
        q_y = (q * (support == tokens.unsqueeze(-1))).sum(-1)
        q_at = (q.unsqueeze(-2) * (index[:, :k].unsqueeze(-1) == support.unsqueeze(-2))).sum(-1)  # q_j at p's candidates [B, k, C]
    if q is not None:
        threshold = torch.where(q_y > 0, (p_y / q_y.clamp_min(1e-30)).clamp_max(1), torch.zeros_like(p_y))
    u = torch.stack([torch.rand(k + 1, device=dev, generator=g) for g in generators])  # [B, k + 1]
    exact = u[:, :k] < threshold
    ok = exact
    relaxed_rows = [p.relaxed and not p.greedy for p in params]
    if any(relaxed_rows):
        gates = [p.soft_gate if r else None for p, r in zip(params, relaxed_rows)]
        rule = _rows("rule", [[float(r), p.soft_scale, *(g or (0, 0.0))] for p, r, g in zip(params, relaxed_rows, gates)], dev)
        boosted = u[:, :k] * rule[:, 1:2] * (1.0 if q is None else q_y) < p_y  # accept_soft: u q < e^s p
        if q is not None:
            boosted = boosted & (q_y > 0)  # a draft its law never gives: rejected, as by the exact test
        if any(g is not None for g in gates):  # gated rows: only drafts inside the gate get e^s (top 0: no gate)
            inside = soft_gated(p_y, law[:, :k], (rule[:, 2:3], rule[:, 3:4]))
            boosted = boosted & ((rule[:, 2:3] <= 0) | inside)
        ok = exact | ((rule[:, :1] > 0) & boosted)  # rows not relaxed: exact
    prefix = torch.cumprod(ok.to(torch.int64), dim=1)
    accepted = prefix.sum(1)
    # the law at the first rejection (without its drafted token), or the bonus law after k acceptances
    at = accepted.view(b, 1, 1).expand(b, 1, c)
    sel, sel_index = law.gather(1, at).squeeze(1), index.gather(1, at).squeeze(1)  # [B, C]
    rejected = (accepted < k).view(b, 1)
    p_sel = sel
    if q_at is None:  # max(p - q, 0) for a point mass: p without the drafted token
        drafted = tokens.gather(1, accepted.clamp_max(k - 1).view(b, 1))
        sel = torch.where(rejected & (sel_index == drafted), torch.zeros_like(sel), sel)
    else:
        q_sel = q_at.gather(1, accepted.clamp_max(k - 1).view(b, 1, 1).expand(b, 1, c)).squeeze(1)
        sel = torch.where(rejected, (sel - q_sel).clamp_min(0), sel)
    sel = torch.where(sel.sum(-1, keepdim=True) > 0, sel, p_sel)  # no residual mass: a rounding rejection, draw from p
    cdf = sel.cumsum(-1)
    draw = torch.searchsorted(cdf, (u[:, k:] * cdf[:, -1:]).contiguous(), right=True).clamp_max(c - 1)
    correction = sel_index.gather(1, draw).squeeze(1)
    flags = prefix.bool() & ~exact
    if argmax is not None:  # greedy rows: the exact-match prefix and the argmax after it
        greedy = _rows("greedy", [[float(p.greedy)] for p in params], dev).view(b) > 0
        g_acc = torch.cumprod((tokens == argmax[:, :k]).to(torch.int64), dim=1).sum(1)
        accepted = torch.where(greedy, g_acc, accepted)
        correction = torch.where(greedy, argmax.gather(1, g_acc.view(b, 1)).squeeze(1), correction)
        flags = flags & ~greedy.view(b, 1)
    return accepted, correction, flags, argmax


def small_laws(scores, params):
    """`distribution` for each row of a few scores at once: scores [B, W] (W draft candidates), one SamplingParams per
    row (greedy rows get the point mass at their argmax)."""
    b, w = scores.shape
    rows = _rows("small", [[max(p.temperature, 1e-6), p.top_k if 0 < p.top_k < w else w, p.top_p, float(p.greedy)] for p in params],
                 scores.device)
    x = scores.float() / rows[:, :1]
    ordered, order = x.sort(dim=-1, descending=True)
    kth = ordered.gather(1, (rows[:, 1:2].long() - 1))
    probs = x.masked_fill(x < kth, float('-inf')).softmax(-1)  # top-k with ties, then the softmax
    sorted_p = probs.gather(1, order)
    keep = (sorted_p.cumsum(-1) - sorted_p < rows[:, 2:3]) | (rows[:, 2:3] >= 1)  # the nucleus in descending order
    law = torch.zeros_like(probs).scatter(1, order, sorted_p * keep)
    law = law / law.sum(-1, keepdim=True)
    point = torch.zeros_like(law).scatter_(1, x.argmax(-1, keepdim=True), 1)
    return torch.where(rows[:, 3:4] > 0, point, law)


def sample_lattice(candidates, scores, params, generators):
    """Sampled drafts from DFlash2's candidate lattice for a whole batch: candidates [B, k, W] token ids, scores
    [B, k, W, W] (the score of each candidate given the previous step's choice). Step j draws from `distribution`
    over the W scores that follow the previous choice, as the per-row walk did, with each row's k uniforms drawn
    at once from its own generator (inverse CDF; equal in distribution to one multinomial per step). Returns
    (tokens [B, k], laws [B, k, W]): the drafts and the realized conditional law q of each."""
    b, k, w = candidates.shape
    dev = candidates.device
    u = torch.stack([torch.rand(k, device=dev, generator=g) for g in generators])  # [B, k]
    local = torch.zeros(b, 1, dtype=torch.int64, device=dev)
    tokens, laws = [], []
    for j in range(k):
        row = scores[:, j].gather(1, local.view(b, 1, 1).expand(b, 1, w)).squeeze(1)  # [B, W] after the previous choice
        law = small_laws(row, params)
        cdf = law.cumsum(-1)
        local = torch.searchsorted(cdf, (u[:, j:j + 1] * cdf[:, -1:]).contiguous(), right=True).clamp_max(w - 1)
        tokens.append(candidates[:, j].gather(1, local).squeeze(1))
        laws.append(law)
    return torch.stack(tokens, 1), torch.stack(laws, 1)


def gate_slots(p):
    """A sampled row's row_params[4:8] for kernels/sampled_verify.py: (gate top_k or 0, e^-accept_soft, gate margin,
    0)."""
    gate = p.soft_gate if p.relaxed else None
    return (float(gate[0]) if gate else 0.0, p.soft_scale, gate[1] if gate else 0.0, 0.0)


def _verify_fused(tokens, logits, params, rng, q, support, candidates=None, on_wait=None):
    """verify_batch through kernels/sampled_verify.py: one vocabulary top-k, then one program per row. None when a
    row's top-k ties run past its candidates (the caller takes the candidate-law path)."""
    from hibana.engine import sampling_rng
    from hibana.kernels.sampled_verify import verify_candidates
    b, k = tokens.shape
    compact = isinstance(logits, tuple)
    if compact:
        ids, vals = logits
        dev = vals.device
        c = min(candidates, vals.shape[-1])
        values, order = vals.topk(c, dim=-1)
        index = ids.gather(-1, order)
        check_fit = c == candidates
    else:
        dev = logits.device
        c = min(logits.shape[-1], max((p.top_k for p in params if not p.greedy), default=1) + 64)
        values, index = logits.topk(c, dim=-1)
        check_fit = True
    row_params = sampling_rng.rows("verify-params", [[1.0, 1, 1.0, 0.0, 0.0, 0, 0, 0] if p.greedy else
                                                     [max(p.temperature, 1e-6), min(p.top_k, c), p.top_p, float(p.relaxed),
                                                      *gate_slots(p)] for p in params], torch.float32, dev)
    rng_t = sampling_rng.rows("verify-rng", rng, torch.int64, dev)
    accepted, correction, flags, fit = verify_candidates(values, index, tokens, row_params, rng_t, q, support)
    greedy = [p.greedy for p in params]
    if check_fit:
        greedy_t = torch.tensor(greedy, device=dev) if any(greedy) else torch.zeros_like(fit, dtype=torch.bool)
        fits = fit.bool().logical_or(greedy_t).all()
        if on_wait is not None:
            on_wait()
        if not bool(fits):
            return None
    argmax = None
    if any(greedy):  # greedy rows: the exact-match prefix and the argmax after it, as the greedy path
        argmax = compact_argmax(ids, vals) if compact else logits.argmax(-1)
        g = _rows("greedy", [[float(x)] for x in greedy], dev).view(b) > 0
        g_acc = torch.cumprod((tokens == argmax[:, :k]).to(torch.int64), dim=1).sum(1)
        accepted = torch.where(g, g_acc, accepted)
        correction = torch.where(g, argmax.gather(1, g_acc.view(b, 1)).squeeze(1), correction)
        flags = flags * (~g).view(b, 1)
    return accepted, correction, flags.bool(), argmax
