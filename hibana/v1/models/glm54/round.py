"""GLM-5.4 TP4 speculative round with DFlash2 adaptive width verification.

    draft    DFlash2 proposes 7 candidates and cumulative predecessor-conditioned lattice confidence
    width    select_width picks the shortest triggered verification width (e.g. 4/5/6/8 via GLM54_ADAPT)
    verify   TP4 target replays a captured CUDA graph for [anchor, drafts[:width-1]] across all 4 Sparks
    accept   exact greedy acceptance via hibana.v1.runtime.acceptance.decide_greedy (with target bonus)
    commit   committed target taps feed directly back into DFlash2's 2,048-slot ring KV cache
"""

from __future__ import annotations

import os
import time

import torch

from hibana.v1.contract import Round
from hibana.v1.models.glm54.draft import BLOCK_SIZE, WINDOW, proposal_logits, replay_enabled
from hibana.v1.models.glm54.graphs import VerifyGraphs
from hibana.v1.models.glm54.settings import adaptive_width
from hibana.v1.models.glm54.target import fabric
from hibana.v1.models.glm54.target.redistribute import OUTPUT_RANK
from hibana.v1.runtime.acceptance import decide_greedy

__all__ = ["Glm54Round", "accept", "adaptive_width", "select_width", "verify_widths"]


def verify_widths(policy, maximum):
    return tuple(low for low, _ in policy or ()) + (maximum,)


def select_width(confidence, policy, maximum):
    """Pick the shortest triggered width, entirely on the draft device."""
    width = maximum
    for low, threshold in reversed(policy):
        # Matching the first LOW candidates is necessary to improve on
        # LOW-1 accepted tokens plus the target bonus.
        width = torch.where(confidence[low - 1] >= threshold, width, low)
    return width


def accept(proposal, targets):
    """Use the pinned Hibana v1 exact acceptor, including a target bonus."""
    decision = decide_greedy(proposal[None], targets[None], None, lambda: None)
    n = decision.accepted[0]
    return decision.drafts[0][:n] + [decision.targets[0][n]]


class Glm54Round(Round):
    """Single-request TP4 speculative round following the hibana/v1 Round contract."""

    def __init__(self, executor, proposer=None):
        self.ex = executor
        self.model = getattr(executor, "model", executor)
        self.proposer = proposer if proposer is not None else getattr(self.model, "draft", None)
        self.device = getattr(self.model, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.rank = getattr(self.model, "rank", 0)
        self.speculate = self.model.dflash
        self.k = BLOCK_SIZE - 1
        self.steps = BLOCK_SIZE
        self.verify_rows = int(os.environ.get("GLM54_VERIFY_ROWS", BLOCK_SIZE))
        if not 2 <= self.verify_rows <= BLOCK_SIZE:
            raise ValueError(f"GLM54_VERIFY_ROWS must be in [2,{BLOCK_SIZE}]")
        self.adapt = adaptive_width(os.environ.get("GLM54_ADAPT", "off"), self.verify_rows)
        self.widths = verify_widths(self.adapt, self.verify_rows)
        self.draft_mode = os.environ.get("GLM54_DRAFT", "triton")
        self.draft_parts = getattr(getattr(self.model, "draft_workers", None), "parts", 1)
        self.graphs: VerifyGraphs | None = None
        self.reset_stats()

    def capture_graphs(self, log=None) -> None:
        if self.graphs is None:
            self.graphs = VerifyGraphs(self.model, widths=self.widths)
        self.graphs.capture(log=log)

    @property
    def bytes(self) -> int:
        return 0 if self.graphs is None else self.graphs.bytes

    def _propose(self, anchor: int, start: int):
        model = self.model
        readout = getattr(model, "readout", None)
        mode = self.draft_mode if replay_enabled(self.draft_mode, start) else "eager"
        parallel = mode == "triton" and self.draft_parts > 1
        score_path = self.adapt is not None
        if readout is None and not parallel and not score_path:
            if self.rank == OUTPUT_RANK:
                return model.draft.propose(anchor, model.draft_embed, model.head)
            return None
        hidden = None
        if parallel:
            block, hidden = model.draft_workers.proposal_hidden(
                anchor, model.draft_embed, short=start < WINDOW - 1
            )
        elif self.rank == OUTPUT_RANK:
            block, hidden = model.draft.proposal_hidden(anchor, model.draft_embed)
        if readout is not None:
            logits = readout.draft_logits(hidden, mode)
        elif self.rank == OUTPUT_RANK:
            logits = proposal_logits(hidden, model.head, mode=mode)
        if self.rank == OUTPUT_RANK:
            if score_path:
                return model.draft.proposal_select(block, hidden, logits, confidence=True)
            return model.draft.proposal_select(block, hidden, logits)
        return None

    def broadcast_packet(self, data: list[int] | None) -> list[int]:
        if self.rank == OUTPUT_RANK:
            buf = torch.tensor(data, dtype=torch.int32, device=self.device)
        else:
            buf = torch.empty(BLOCK_SIZE, dtype=torch.int32, device=self.device)
        if buf.numel() != BLOCK_SIZE:
            raise ValueError("Bad control packet size")
        return fabric.broadcast(buf, src=OUTPUT_RANK).tolist()

    def step(self, anchor: int, start: int, *, max_rows: int | None = None) -> tuple[list[int], int]:
        """Verify a draft prefix or run one target row at the end of the KV cache."""
        t0 = time.perf_counter()
        width = self.verify_rows if max_rows is None else min(self.verify_rows, max_rows)
        use_spec = self.speculate and width >= 2
        if use_spec:
            proposal = self._propose(anchor, start)
            t1 = time.perf_counter()
            extra = 4 if self.adapt is not None else 0
            if self.rank == OUTPUT_RANK:
                if self.adapt is not None:
                    proposal, confidence = proposal
                    selected = select_width(confidence, self.adapt, self.verify_rows)
                    packet = (proposal.new_tensor([anchor]), proposal, selected.expand(extra))
                else:
                    packet = (proposal.new_tensor([anchor]), proposal)
                ids = torch.cat(packet).int()
            else:
                ids = torch.empty(BLOCK_SIZE + extra, dtype=torch.int32, device=self.device)
            fabric.broadcast(ids, src=OUTPUT_RANK)
            if extra:
                width = min(width, int(ids[BLOCK_SIZE]))
            ids = ids[:width]
        else:
            t1 = t0
            width = 1
            ids = torch.tensor([anchor], dtype=torch.int32, device=self.device)

        runner = self.graphs.replay if self.graphs is not None else self.model
        result = runner.forward(ids, start)
        t2 = time.perf_counter()
        data = None
        if self.rank == OUTPUT_RANK:
            targets, taps = result
            committed = accept(proposal[:width - 1], targets) if use_spec else [int(targets[0])]
            # Only committed target rows may enter the DFlash2 ring, including the final single row.
            if self.speculate and self.proposer is not None and taps is not None:
                n = len(committed)
                if isinstance(taps, torch.Tensor):
                    self.proposer.ingest(taps[:n], start, projected=True)
                else:
                    self.proposer.ingest({k: v[:n] for k, v in taps.items()}, start)
            data = committed + [-1] * (BLOCK_SIZE - len(committed))
        tokens = [tok for tok in self.broadcast_packet(data) if tok >= 0]
        if use_spec:
            self.rounds += 1
            self.proposed += width - 1
            self.accepted += len(tokens) - 1
            self.emitted += len(tokens)
            self.draft_seconds += t1 - t0
            self.verify_seconds += t2 - t1
            self.accept_seconds += time.perf_counter() - t2
        return tokens, width

    def round(self, reqs) -> None:
        if len(reqs) != 1:
            raise ValueError("GLM-5.4 TP4 v1 round serves single-stream requests (len(reqs) == 1)")
        req = reqs[0]
        anchor = int(getattr(req, "pending_token", req.output_ids[-1]))
        pos = int(getattr(req, "position", req.context_len))
        tokens, _ = self.step(anchor, pos, max_rows=self.model.capacity - pos)
        self.waiting()
        if hasattr(req, "commit"):
            req.commit(tokens)
        else:
            for tok in tokens:
                req.push(int(tok))
                if req.finished:
                    break

    def ingest_prefill(self, req, ids, start: int, result) -> None:
        del req, ids
        if self.proposer is not None and result is not None:
            self.proposer.ingest(result[1], start)

    def start(self, req, token: int) -> None:
        del req, token

    def ready(self, req) -> bool:
        del req
        return self.speculate and self.verify_rows > 1
