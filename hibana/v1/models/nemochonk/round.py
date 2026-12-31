"""One speculative round: draft, verify in one forward, accept, commit, feed the drafter back."""

from __future__ import annotations

import time

import torch

from hibana.engine.contracts import StepInputs, VerifiedFeatures
from hibana.engine.grammar import apply_bitmask, verify_masks
from hibana.engine.sampler import request_logprobs
from hibana.engine.upload import upload
from hibana.v1.contract import Round
from hibana.v1.models.nemochonk.depth import Depths
from hibana.v1.models.nemochonk.graphs import VerifyGraphs, shortlist, verify_context
from hibana.v1.models.nemochonk.target.gdp import DeltaProduct
from hibana.v1.models.nemochonk.target.kernels import gdp_verify, nemochonk_ops
from hibana.v1.runtime import acceptance


class NemoChonkRound(Round):
    def __init__(self, executor, proposer):
        super().__init__(executor, proposer)
        self.depth_policy = Depths(executor.max_batch, self.k, proposer.copy_key)
        pool, n = executor.state_pool, executor.max_batch
        # what each verified row fed the recurrence, and the convolution window after it, stacked over the layers like the
        # pool's state: a commit replays the accepted rows and copies the last one's window
        self.replay = torch.zeros((len(pool.layer_ids), n, self.steps, gdp_verify.replay_width(pool.ssm_all.shape[2])),
                                  dtype=torch.bfloat16, device=self.device)
        self.conv = torch.zeros((len(pool.layer_ids), n, self.steps, *pool.conv_all.shape[2:]), dtype=pool.conv_all.dtype, device=self.device)
        self._by_layer = tuple({layer: t[j] for j, layer in enumerate(pool.layer_ids)} for t in (self.replay, self.conv))
        mixers = {b.mixer.layer_id: b.mixer for b in executor.model.blocks if isinstance(b.mixer, DeltaProduct)}
        self.gates = torch.stack([torch.stack([mixers[i].A_log, mixers[i].dt_bias]) for i in pool.layer_ids])
        self._relaxed = torch.empty((2, n), dtype=torch.float32, pin_memory=True)
        self.graphs: dict[int, VerifyGraphs] = {}

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.replay, self.conv))

    def context(self, b: int, rows: int, positions, slots, pages, extras):
        return verify_context(self.ex, self.proposer.requirements.features, b, rows, positions, slots, pages, extras, *self._by_layer)

    def capture_graphs(self, log=None) -> None:
        for depth, sizes in self.depth_policy.verified().items():
            self.graphs[depth] = VerifyGraphs(self, depth, sizes)
            self.graphs[depth].capture(log=log)
        self.proposer.capture_graphs(log=log, depths=self.depth_policy.depths)

    @torch.inference_mode()
    def round(self, reqs) -> None:
        started = time.perf_counter()
        ex, b = self.ex, len(reqs)
        if any(r.committed_len != r.context_len - 1 for r in reqs):
            raise ValueError("pending input does not follow the committed prefix")
        pages = ex.state.reserve(reqs, self.steps).view(b, self.steps)
        tokens, positions, slots = upload([[r.output_ids[-1] for r in reqs], [r.committed_len for r in reqs], [r.slot for r in reqs]],
                                          torch.int64, self.device)
        slots = slots.to(torch.int32)
        proposal = self.proposer.propose(reqs, pages, StepInputs(tokens, positions, slots), graphs=ex.use_graphs,
                                         depth=self.depth_policy.choose(reqs))
        y = proposal.tokens
        drafted = time.perf_counter()

        rows = y.shape[1] + 1
        norm, ids, logits, argmax = self._verify(reqs, torch.cat([tokens.unsqueeze(1), y], dim=1), positions, slots, pages[:, :rows])
        if any(r.grammar is not None or r.params.logprobs or r.params.relaxed for r in reqs):  # these read the whole vocabulary
            ids, logits = None, ex.model.lm_head.dense(ids, logits)
            if self._constrain(reqs, y, logits):
                argmax = logits.argmax(-1)
        verified = time.perf_counter()

        sampled = any(not r.params.greedy for r in reqs)
        if sampled:
            decision = acceptance.decide_sampled(reqs, proposal, logits.view(b, rows, -1), ids if ids is None else ids.view(b, rows, -1))
        else:
            decision = acceptance.decide_greedy(y, argmax.view(b, rows), acceptance.relaxed_matches(reqs, logits, y, self._relaxed), self.waiting)
        outputs = acceptance.emitted(reqs, decision)
        logprobs = request_logprobs(reqs, logits, outputs, rows)  # none without a request that asked, so never from a shortlist
        self._commit(reqs, [len(out) for out in outputs])
        acceptance.publish(self, reqs, decision, outputs, logprobs, sampled=sampled)
        self.proposer.accepted_batch(reqs, outputs, VerifiedFeatures(norm.view(b, rows, -1)))
        self.rounds += 1
        self.draft_seconds += drafted - started
        self.verify_seconds += verified - drafted
        self.accept_seconds += time.perf_counter() - verified

    def _verify(self, reqs, block: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor, pages: torch.Tensor):
        """The final norm, the head's shortlist (`Bf16Linear.shortlist`) and the argmax of every verified row, one request
        after another."""
        ex, (b, rows) = self.ex, block.shape
        positions = (starts.unsqueeze(1) + torch.arange(rows, device=self.device)).reshape(-1)
        attended = [ex.state.step_pages(r)[:r.committed_len + rows] for r in reqs]
        seqs = [(r.committed_len, rows, p) for r, p in zip(reqs, attended)]
        if ex.use_graphs and rows - 1 in self.graphs:
            return self.graphs[rows - 1].run(block.reshape(-1), positions, slots, pages.reshape(-1), attended, ex.variant(seqs))
        ctx = self.context(b, rows, positions, slots, pages.reshape(-1), ex.extras.for_verify(reqs, block[:, 1:], seqs))
        norm = ex.model.forward(block.reshape(-1), ctx)["norm"]
        return norm, *shortlist(ex.model, norm)

    @staticmethod
    def _constrain(reqs, drafts: torch.Tensor, logits: torch.Tensor) -> bool:
        """Mask the rows of grammar-constrained requests in place, each by the state after the drafts before it."""
        if not any(r.grammar is not None for r in reqs):
            return False
        rows = drafts.shape[1] + 1
        masks = verify_masks(reqs, drafts.tolist(), logits.shape[-1])
        for i, r in enumerate(reqs):
            if r.grammar is not None:
                apply_bitmask(logits[i * rows:(i + 1) * rows], masks[i * rows:(i + 1) * rows])
        return True

    def _commit(self, reqs, counts: list[int]) -> None:
        """Keep each request's first `counts` rows."""
        state = self.ex.state
        slots, kept = upload([[r.slot for r in reqs], counts], torch.int32, self.device)
        gdp_verify.commit(self.replay, self.gates, state.recurrent.ssm_all, slots, kept)
        nemochonk_ops.gdp_commit_conv(state.recurrent.conv_all, self.conv, slots, kept)
        for r, n in zip(reqs, counts):
            state.commit(r, n)
