"""Drafts for a round: a copy of the request's own text when one is pending, else the MTP layer's."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from hibana.engine import sampling_rng
from hibana.engine.contracts import Capabilities, FeatureRequest, ProposerContext, ProposerRequirements
from hibana.engine.rejection import Proposal
from hibana.engine.upload import upload
from hibana.v1.models.nemochonk.draft.copy import CopyIndex
from hibana.v1.models.nemochonk.draft.graphs import DraftGraphs, draw
from hibana.v1.models.nemochonk.draft.head import CANDIDATES, DraftHead, likely_tokens
from hibana.v1.models.nemochonk.target.mtp import MtpLayer
from hibana.v1.models.nemochonk.target.weights import Weights

STOP_BELOW = 0.9  # a sampled single request stops drafting once its drafts' joint probability falls below this


@dataclass
class DraftState:
    """The drafter's place in a request: K/V for the tokens before `position`, from the second one on."""

    position: int = 0
    hidden: torch.Tensor | None = None  # [1, width]: the target's final norm at `position` - 1
    token: int | None = None  # the pending token, at `position`
    copies: CopyIndex = field(default_factory=CopyIndex)


class Drafter:
    def __init__(self, layer: MtpLayer, head: DraftHead, context: ProposerContext, k: int):
        self.layer, self.head, self.context, self.k = layer, head, context, k
        self.requirements = ProposerRequirements(
            "mtp", FeatureRequest(final_norm=True), persistent_bytes=layer.bytes + head.bytes, greedy_only=False, max_depth=k,
            capabilities=Capabilities(short_drafts=True, stored_payload=True))
        self.graphs: DraftGraphs | None = None
        t = layer.target
        self.cache_identity = (t.model_id, t.model_revision, "nemochonk-v1-mtp")
        self.cache_hits = self.cache_fallbacks = 0  # resumed requests whose snapshot had, or lacked, the drafter's row

    @staticmethod
    def _state(req) -> DraftState:
        if req.proposer_state is None:
            req.proposer_state = DraftState()
        return req.proposer_state

    # ---- a request's lifecycle ----
    def ingest_prefill(self, req, ids: list[int], start: int, result) -> None:
        """Target rows [start, start + len(ids)) are committed: write the drafter's K/V for them."""
        state, norm, end = self._state(req), result["norm"], start + len(ids)
        if start and state.hidden is None:
            snap = req.match.snapshot if req.match is not None else None
            kept = snap.auxiliary.get(self.cache_identity) if snap is not None else None
            if kept is not None and kept[0] == start:
                state.hidden = kept[1].view(1, -1)
                self.cache_hits += 1
            else:  # a snapshot without the row before `start`: this chunk's first row stands in for it
                state.hidden = norm[:1]
                self.cache_fallbacks += 1
        before = torch.cat([state.hidden, norm[:-1]]) if start else norm[:-1]
        first = max(1, start)  # nothing precedes the first token, so it has no draft row
        if first < end:
            self.layer.write_kv(upload(ids[first - start:], torch.int64, self.context.device), before, req.pages[first:end])
        state.position, state.hidden = end, norm[-1:].clone()
        for position, snap in getattr(req, "private", {}).items():
            if start < position <= end:
                snap.auxiliary[self.cache_identity] = (position, norm[position - start - 1].clone())

    def start(self, req, token: int) -> None:
        self._state(req).token = token

    def ready(self, req) -> bool:
        return req.proposer_state is not None and req.proposer_state.token is not None

    def prepare_release(self, req, snapshot) -> None:
        state = req.proposer_state
        if state is not None and state.hidden is not None and state.position == snapshot.position:
            snapshot.auxiliary[self.cache_identity] = (snapshot.position, state.hidden[0].clone())

    def release(self, req) -> None:
        req.proposer_state = None

    # ---- a round ----
    def copy_key(self, req, depth: int) -> bool:
        return self._copy(req, depth) is not None

    def _copy(self, req, depth: int) -> list[int] | None:
        copies = self._state(req).copies
        copies.read(req)
        return copies.draft(depth)

    def propose(self, requests, pages: torch.Tensor, inputs, *, graphs: bool, depth: int) -> Proposal:
        """Up to `depth` drafts a request. The first step also writes the pending token's K/V, to pages[:, 0]."""
        states = [self._state(r) for r in requests]
        if any(s.position != r.context_len - 1 or s.token != r.output_ids[-1] for s, r in zip(states, requests)):
            raise ValueError("the drafter does not follow the committed prefix")
        hidden = torch.cat([s.hidden for s in states])
        if len(requests) == 1 and (copied := self._copy(requests[0], depth)) is not None:
            self._write_kv(inputs.tokens, hidden, pages[0, :1])
            return Proposal(upload(copied, torch.int64, self.context.device).view(1, -1))
        sampled = any(not r.params.greedy for r in requests)
        attended = [torch.cat([r.pages[1:r.context_len - 1], pages[i, :depth]]) for i, r in enumerate(requests)]
        rows = pages[:, :depth].t().contiguous()
        params, rng = self._draws(requests, depth)
        stops = sampled and len(requests) == 1 and depth > 1
        graphs = graphs and self.graphs is not None
        if graphs and not stops and self.graphs.one_graph(len(requests), depth, max(a.shape[0] for a in attended)):
            _, tokens, laws, supports = (t.clone() for t in self.graphs.run(inputs.tokens, hidden, rows, attended, params, rng))
        else:
            tokens, laws, supports = self._steps(inputs.tokens, hidden, rows, attended, params, rng, graphs, stops)
        return Proposal(tokens, laws, supports) if sampled else Proposal(tokens)

    def _steps(self, token, hidden, rows, attended, params, rng, graphs: bool, stops: bool):
        drafts, joint, depth = [], 1.0, rows.shape[0]
        for j in range(depth):
            seen = [a[:a.shape[0] - depth + j + 1] for a in attended]
            if graphs:
                hidden, tokens, laws, supports = self.graphs.run(token, hidden, rows[j:j + 1], seen, params, rng[j:j + 1], step=j)
                step = tokens[:, 0].clone(), laws[:, 0].clone(), supports[:, 0].clone()
            else:
                self.layer.plan(seen)
                hidden = self.layer.forward(token, hidden, rows[j])
                step = draw(self.head, hidden, params, rng[j])
            drafts.append(step)
            token, law, ids = step
            if stops and j + 1 < depth:
                joint *= float((law * (ids == token.unsqueeze(1))).sum())
                if joint < STOP_BELOW:
                    break
        return tuple(torch.stack(column, 1) for column in zip(*drafts))

    def _draws(self, requests, depth: int) -> tuple[torch.Tensor, torch.Tensor]:
        """What `draw` samples with: params [b, 5] and each step's (seed, offset) [depth, b, 2]."""
        d = self.context.device
        params = [[max(p.temperature, 1e-6), p.top_k if 0 < p.top_k < CANDIDATES else 0, p.top_p, float(p.greedy), p.min_p]
                  for p in (r.params for r in requests)]
        offsets = sampling_rng.offsets(requests, sampling_rng.DRAFT)
        rng = [[r.rng_seed, o + j] for j in range(depth) for r, o in zip(requests, offsets)]
        return (sampling_rng.rows("nemochonk-draft-params", params, torch.float32, d),
                sampling_rng.rows("nemochonk-draft-rng", rng, torch.int64, d).view(depth, len(requests), 2))

    def accepted_batch(self, requests, emitted: list[list[int]], features) -> None:
        """The round's tokens are committed. The pending token's row is written already; the rest hold drafted hidden
        rows until the target's replace them here."""
        tokens, hidden, pages = [], [], []
        for i, (req, out) in enumerate(zip(requests, emitted)):
            state, count, norm = req.proposer_state, len(out), features.norm[i]
            if state.position != req.committed_len - count:
                raise ValueError("the drafter does not follow the committed prefix")
            if count > 1:
                tokens += out[:-1]
                hidden.append(norm[:count - 1])
                pages.append(req.pages[state.position + 1:req.committed_len])
            state.position, state.hidden, state.token = req.committed_len, norm[count - 1:count].clone(), int(out[-1])
        if tokens:
            self._write_kv(upload(tokens, torch.int64, self.context.device), torch.cat(hidden), torch.cat(pages))

    def _write_kv(self, *rows) -> None:
        (self.layer if self.graphs is None else self.graphs).write_kv(*rows)

    def capture_graphs(self, log=None, depths: dict[int, int] | None = None) -> None:
        """`depths`: how deep each batch size drafts."""
        self.graphs = DraftGraphs(self.layer, self.head, self.context.max_context + self.k, depths)
        self.graphs.capture(log=log)

    # ---- the SSD tier ----
    def auxiliary_codec(self):
        """(identity, export, import) of a snapshot's (position, hidden row)."""
        return self.cache_identity, lambda value: value, lambda payload, *, slot=None: (payload[0], payload[1].clone())

    def stored_pages(self) -> list[tuple[str, torch.Tensor]]:
        k, v = self.layer.kv.cache(0)
        return [("draft.0.k", k), ("draft.0.v", v)]


def drafter(spec, model, context: ProposerContext, num_pages: int, padding_rows: int) -> Drafter:
    if spec.name != "mtp":
        raise ValueError(f"the nemochonk engine drafts with its MTP layer, not {spec.name}")
    snap = model.target.snapshot_dir()
    w = Weights(snap)
    try:
        layer = MtpLayer(w, model, num_pages, padding_rows)
    finally:
        w.close()
    return Drafter(layer, DraftHead(model.lm_head.weight, likely_tokens(snap, model.target.vocab_size)), context, spec.depth)
