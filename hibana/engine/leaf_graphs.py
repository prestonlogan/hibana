"""Sibling-leaf verification (HIBANA_LEAF_ALTS=L, HIBANA_LEAF_MAX_DEPTH=D): a sampled round at batch one and depth
k <= D verifies, beside its chain (pending token, drafts y1..yk: rows 0..k), L alternatives to y1 drawn from the
drafter's law at step 0 without y1 and without replacement (kernels/leaf_alts.draw), each a child of the pending token:
rows s..s+L-1 (s = k + 1), at y1's position, on the round's spare reserved pages. When y1 is rejected, the leaves are
tested by recursive rejection sampling (kernels/sampled_verify.verify_leaves; the emitted law stays the target's); an
accepted leaf becomes token 1 (two tokens instead of one) once its rows are promoted into row 1
(kernels/leaf_alts.Promotion: the GDN ring, convolution and PLE windows, the drafter's feature rows, KV and index-key
pages), and the commit and feedback read the main rows as usual.

Rows past the chain: attention sees each leaf as its own request (the committed prefix, the pending token, the leaf);
the GDN recurrence and the causal convolutions treat the last L rows of the one sequence as children of row 0
(kernels/csrc/gdn_verify.cu leaf_n, kernels/verify_conv.py LEAVES, model/flashnext/ple.py). Dense attention only
(every row inside the indexer budget), batch one only.
"""
from __future__ import annotations

import dataclasses
import os

import torch

from hibana.engine import graph_set
from hibana.engine.accept_graphs import SAMPLED_CANDIDATES, AcceptGraphs
from hibana.engine.context import ForwardContext
from hibana.engine.graphs import check_context_capacity
from hibana.engine.spec_graphs import VerifyGraphs, _prefill_wrapper


def config() -> tuple[int, int, int, int]:
    """(position-one leaves, position-two leaves, max depth, max rows); zeroes when off."""
    text = os.environ.get("HIBANA_LEAF_ALTS", "0")
    parts = [int(x) for x in text.split(",")]
    if len(parts) > 2 or not parts[0]:
        return (0, 0, 0, 0)
    l1 = parts[0]
    l2 = parts[1] if len(parts) == 2 else 0
    if l1 <= 0:
        return (0, 0, 0, 0)
    return l1, l2, int(os.environ.get("HIBANA_LEAF_MAX_DEPTH", "4")), int(os.environ.get("HIBANA_LEAF_MAX_ROWS", "0"))


def leaves_for_depth(depth: int, l1_max: int, l2_max: int, max_rows: int, steps: int) -> tuple[int, int]:
    """The leaf layout of one depth inside the row cap: first pos-1 leaf, first pos-2 leaf, second pos-1 leaf,
    then the rest of pos-2 and pos-1."""
    cap = min(max_rows, steps) if max_rows > 0 else steps
    spare = cap - (depth + 1)
    if spare <= 0:
        return (0, 0)
    l1 = l2 = 0
    if l1_max >= 1 and spare >= 1:
        l1 = 1
    if depth >= 2 and l2_max >= 1 and spare - l1 >= 1:
        l2 = 1
    if l1_max >= 2 and spare - l1 - l2 >= 1:
        l1 += 1
    while depth >= 2 and l2 < l2_max and l1 + l2 < spare:
        l2 += 1
    while l1 < l1_max and l1 + l2 < spare:
        l1 += 1
    return l1, l2


class LeafVerifyGraphs(VerifyGraphs):
    def __init__(self, spec, depth: int, leaves1: int, leaves2: int = 0):
        super().__init__(spec, depth, sizes=(1,))
        self.leaves1, self.leaves2 = leaves1, leaves2
        self.leaves = leaves1 + leaves2
        self.rows = self.s_len + self.leaves
        if os.environ.get("HIBANA_LEAF_SELECTING", "0") != "1":
            self.variants = ("dense",)
        if self.rows > spec.steps:
            raise ValueError(f"leaf verify: {self.rows} rows exceed the reserved {spec.steps}")

    def _static(self, b: int) -> dict:
        assert b == 1
        d, s, L, n = self.device, self.s_len, self.leaves, self.rows
        st = {
            "tokens": torch.zeros(n, dtype=torch.int64, device=d),
            "positions": torch.zeros(n, dtype=torch.int64, device=d),
            "rope_positions": torch.zeros(n, dtype=torch.int64, device=d) if self.ex.mrope else None,
            "pages": torch.zeros(n, dtype=torch.int32, device=d),
            "slots": torch.zeros(1, dtype=torch.int32, device=d),
            # attention: the chain, then each leaf as a request of one row
            "qo_indptr": torch.tensor([0] + [s + i for i in range(L + 1)], dtype=torch.int32, device=d),
            "kv_indptr": torch.zeros(L + 2, dtype=torch.int32, device=d),
            "kv_indices": torch.zeros((L + 1) * (self.max_context + 3), dtype=torch.int32, device=d),
            "last_page_len": torch.ones(L + 1, dtype=torch.int32, device=d),
            "cu": torch.tensor([0, n], dtype=torch.int32, device=d),  # the recurrence: one sequence of n rows
            "side": self.ex.extras.buffers(n) if self.ex.extras is not None else None,
            "alts": torch.zeros((1, L), dtype=torch.int64, device=d),
            "leaf_pages": torch.zeros(L, dtype=torch.int32, device=d),
            "host_qo": torch.tensor([0] + [s + i for i in range(L + 1)], dtype=torch.int32),
            "host_last": torch.ones(L + 1, dtype=torch.int32),
            "host_kv_indptr": torch.zeros(L + 2, dtype=torch.int32),
        }
        st["wrapper"] = _prefill_wrapper(self._ws, st)
        st["ctx"] = ForwardContext(
            feature_request=self.spec.proposer.requirements.features,
            mode="verify", kv_pool=self.ex.kv_pool, state_pool=self.ex.state_pool, positions=st["positions"],
            rope_positions=st["rope_positions"],
            pages=st["pages"], seq_len=n, cu_seqlens=st["cu"], seq_slots=st["slots"],
            seq_prefix_lens=[0], seq_lens=[n], verify_steps=n, verify_leaves=self.leaves1, verify_leaves2=self.leaves2,
            verify_scratch=torch.arange(1, dtype=torch.int32, device=d), inter_ssm=self.spec.inter_ssm,
            verify_replay=self.spec.replay.layer_inputs if self.spec.replay is not None else {},
            verify_conv_windows=self.spec.conv_windows, verify_aux_windows=self.spec.aux_windows,
            paged_prefill_wrapper=st["wrapper"], extras=st["side"],
        )
        if "selecting" in self.variants:
            st["row_seq"] = torch.tensor([0] * s + [1 + i for i in range(L)], dtype=torch.int64, device=d)
            st["ctx_sparse"] = dataclasses.replace(
                st["ctx"],
                extras=self.ex.extras.selecting(st["side"], st["kv_indices"], st["kv_indptr"], st["row_seq"], self.max_context),
            )
        return st

    def _plan(self, st: dict, kv_all: list[torch.Tensor], committed: int | None = None,
              leaf_pages: torch.Tensor | None = None, *, variant: str = "dense") -> None:
        s, L = self.s_len, self.leaves
        main = kv_all[0]
        check_context_capacity([main.shape[0]], self.max_context)
        c = main.shape[0] - s if committed is None else committed
        if leaf_pages is None:
            leaf_pages = torch.zeros(L, dtype=torch.int32, device=self.device)
        head1 = main[:c + 1]  # the committed prefix and the pending token
        head2 = main[:c + 2]  # also drafted token 1, the parent of the position-two leaves
        parts = [main]
        for l in range(self.leaves1):
            parts += [head1, leaf_pages[l:l + 1]]
        for m in range(self.leaves2):
            parts += [head2, leaf_pages[self.leaves1 + m:self.leaves1 + m + 1]]
        indptr = st["host_kv_indptr"]
        indptr[0] = 0
        total = c + s
        indptr[1] = total
        at = 2
        for _ in range(self.leaves1):
            total += c + 2
            indptr[at] = total
            at += 1
        for _ in range(self.leaves2):
            total += c + 3
            indptr[at] = total
            at += 1
        kv_indices = st["kv_indices"][:total]
        torch.cat(parts, out=kv_indices)
        if variant == "selecting":
            st["kv_indptr"].copy_(indptr)
        else:
            self.ex.attention.paged_prefill(st["wrapper"], st["host_qo"], indptr, kv_indices, st["host_last"],
                                            causal=True, guard=False, page_size=1)

    def _prologue(self, st: dict) -> None:
        """The leaf rows' inputs from row 1's and the round's alternatives / pages (inside the graph)."""
        s, L = self.s_len, self.leaves
        st["tokens"][s:].copy_(st["alts"].view(-1))
        l1, l2 = self.leaves1, self.leaves2
        if l1:
            st["positions"][s:s + l1].copy_(st["positions"][1:2].expand(l1))
            if st["rope_positions"] is not None:
                st["rope_positions"][s:s + l1].copy_(st["rope_positions"][1:2].expand(l1))
        if l2:
            st["positions"][s + l1:].copy_(st["positions"][2:3].expand(l2))
            if st["rope_positions"] is not None:
                st["rope_positions"][s + l1:].copy_(st["rope_positions"][2:3].expand(l2))
        st["pages"][s:].copy_(st["leaf_pages"])
        side = st["side"]
        if side is not None and side.qsa_members is not None:
            zero = torch.zeros_like(st["leaf_pages"])
            if l1:
                # row 1's key group with its own page replaced by the leaf's
                side.qsa_members[s:s + l1].copy_(side.qsa_members[1:2].expand(l1, -1))
                side.qsa_members[s:s + l1, -1].copy_(st["leaf_pages"][:l1])
                side.qsa_writes[s:s + l1].copy_(torch.where(side.qsa_writes[1:2] != 0, st["leaf_pages"][:l1], zero[:l1]))
            if l2:
                # row 2's key group with its own page replaced by the leaf's
                side.qsa_members[s + l1:].copy_(side.qsa_members[2:3].expand(l2, -1))
                side.qsa_members[s + l1:, -1].copy_(st["leaf_pages"][l1:])
                side.qsa_writes[s + l1:].copy_(torch.where(side.qsa_writes[2:3] != 0, st["leaf_pages"][l1:], zero[l1:]))

    def _prewarm_draw_pos12(self) -> None:
        from hibana.kernels import leaf_alts
        width = int(getattr(self.spec.proposer, "sample_width", 0))
        if width <= 0:
            return
        probs = ((torch.arange(width, dtype=torch.float32, device=self.device) + 1) / (width + 1)).view(1, 1, width).expand(1, 2, width).contiguous()
        support = torch.arange(width, dtype=torch.int64, device=self.device).view(1, 1, width).expand(1, 2, width).contiguous()
        tokens = torch.zeros((1, max(2, self.s_len)), dtype=torch.int64, device=self.device)
        out = torch.zeros((1, self.leaves), dtype=torch.int64, device=self.device)
        leaf_alts.draw_pos12(probs, support, tokens, 1, 0, self.leaves1, self.leaves2, out)

    def capture(self, log=None) -> None:
        if os.environ.get("HIBANA_QSA_TOPK_CUDA", "0") == "1" and "selecting" in self.variants:
            from hibana.kernels.qsa.selection import prewarm_cuda_topk
            prewarm_cuda_topk(self.device)
        self._prewarm_draw_pos12()
        st = self._static(1)
        self._st[1] = st
        self._plan(st, [torch.zeros(self.s_len + 1, dtype=torch.int32, device=self.device)])

        def warm():
            self._prologue(st)
            self.ex.model.logits(self.ex.model.forward(st["tokens"], st["ctx"])["norm"]).argmax(-1)

        def body():
            self._prologue(st)
            out = self.ex.model.forward(st["tokens"], st["ctx"])
            st["norm"] = out["norm"]
            st["features"] = out.get("features")
            logits = self.ex.model.logits(out["norm"])
            st["argmax"] = logits.argmax(-1)
            st["logits"] = logits
        self._graphs[1, "dense"] = graph_set.capture(self._pool, body, warmup=warm)
        if "selecting" in self.variants:
            def sparse_body():
                self._prologue(st)
                self._sparse_body(st)
            self._graphs[1, "selecting"] = graph_set.capture(self._pool, sparse_body)
        if log:
            kinds = "dense and selecting " if "selecting" in self.variants else ""
            log(f"  captured {kinds}leaf verify graph: depth {self.s_len - 1}, {self.leaves} leaves")

    def _leaf_ple(self, st: dict, r0, y) -> None:
        """Each leaf's PLE row (the n-gram ending in the leaf after the pending token): a one-draft gather writes the
        pending token's row and the leaf's into rows s-1+l, s+l; leaves last to first, so each overwrites only the row
        before it, and the chain's gather (extras.fill) rewrites rows 0..s-1 afterwards."""
        ext, side, s = self.ex.extras, st["side"], self.s_len
        if side.ple_rows is None:
            return
        hp = [ext._history(r0, r0.context_len - 1) + [r0.output_ids[-1]]]
        # Pos-2 rows first, pos-1 rows next, and the chain last: overlapping scratch rows are rewritten in parent order.
        for m in reversed(range(self.leaves2)):
            pair = torch.cat([y[:, 0:1], st["alts"][:, self.leaves1 + m:self.leaves1 + m + 1]], dim=1).contiguous()
            at = s + self.leaves1 + m
            ext.ple.verify_rows_device(hp, pair, ext.eos, out=side.ple_rows[at - 2:at + 1])
        for l in reversed(range(self.leaves1)):
            ext.ple.verify_rows_device(hp, st["alts"][:, l:l + 1].contiguous(), ext.eos,
                                       out=side.ple_rows[s + l - 1:s + l + 1])

    def run_leaves(self, batch, variant: str = "dense"):
        """Replay for a leaf round (Verification.leaf_pages set, the alternatives drawn into st["alts"]). Returns the
        chain's (norm rows, logits, features) like `run` (rows 0..s-1; the leaves' rows follow in the buffers)."""
        from hibana.kernels import flashnext_fast
        st = self._st[1]
        s = self.s_len
        r0 = batch.requests[0]
        delta = r0.rope.delta if r0.rope is not None else 0
        flashnext_fast.fill_verify_1seq(batch.proposal.tokens, batch.pages, r0.output_ids[-1], r0.context_len - 1, delta,
                                        r0.slot, s, st["tokens"], st["positions"], st["rope_positions"], st["pages"], st["slots"])
        st["leaf_pages"].copy_(batch.leaf_pages)
        self._plan(st, batch.kv_pages, r0.committed_len, batch.leaf_pages, variant=variant)
        if st["side"] is not None:
            ext = self.ex.extras
            if st["side"].ple_rows is not None and ext.ple.resident is not None:
                hp = ext._history(r0, r0.context_len - 1) + [r0.output_ids[-1]]
                flashnext_fast.ple_verify_gather_tree_1seq(
                    hp[0], hp[1], hp[2], batch.proposal.tokens, st["alts"],
                    ext.ple._mult_dev, ext.ple._sizes_dev, ext.ple._offsets_dev, ext.ple.resident.rows,
                    st["side"].ple_rows, ext.ple.heads_per_ngram, ext.eos, ext.ple.resident.base,
                    self.leaves1, self.leaves2)
                if st["side"].qsa_members is not None:
                    flashnext_fast.qsa_static_rows_1seq(batch.kv_pages[0], r0.context_len - 1, s, ext.ratio,
                                                        st["side"].qsa_members[:s], st["side"].qsa_writes[:s])
            else:
                self._leaf_ple(st, r0, batch.proposal.tokens)
                ext.fill(st["side"], batch.requests, batch.proposal.tokens,
                         [(r0.context_len - 1, s, batch.kv_pages[0])], s, columns=batch.proposal.columns)
        self._graphs[1, variant].replay()
        layers = {lid: value[:s] for lid, value in st["features"].items()} if st["features"] else None
        if layers is not None and variant == "selecting" and st.get("selecting_queries") is not None:
            layers["queries"] = st["selecting_queries"][:s]
        return st["norm"][:s], st["logits"][:s], st["ctx"], layers, st["logits"][:s]


class LeafAcceptGraphs(AcceptGraphs):
    """AcceptGraphs over a LeafVerifyGraphs: the decision tests the leaves and promotes an accepted one; the commit and
    the feedback read the chain's rows."""

    def __init__(self, spec, verify_graphs: LeafVerifyGraphs):
        super().__init__(spec, verify_graphs)
        self.leaves = verify_graphs.leaves
        self.leaves1, self.leaves2 = verify_graphs.leaves1, verify_graphs.leaves2
        self.promotion = None
        self.leaf_hits_t = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.leaf1_hits_t = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.leaf2_hits_t = torch.zeros(1, dtype=torch.int64, device=self.device)

    def _static(self, b: int) -> dict:
        st = super()._static(b)
        st["leaf"] = torch.full((b,), -1, dtype=torch.int64, device=self.device)
        return st

    def _build_promotion(self) -> None:
        from hibana.kernels.leaf_alts import PAGE, Promotion
        spec, vst, pool = self.spec, self.vg._st[1], self.ex.kv_pool
        n = self.vg.rows
        pr = Promotion(self.device)
        rep = spec.replay
        fused = getattr(rep, "fused", False)
        for t in (rep.raw_k_all, rep.raw_v_all, rep.gates_all, rep.betas_all):  # [(2,) layers, B, heads, steps(, dim)]
            if fused:
                pr.add(t[0, :, 0], 2, half=t.stride(0))
            else:
                pr.add(t[:, 0], 2)
        pr.epoch = rep.fc_epoch if fused else None
        pr.add(spec.conv_windows_all[:, 0], 1)  # [layers, n, steps, C, taps]
        for w in spec.aux_windows.values():  # [n, steps, ...]
            pr.add(w[0], 0)
        for lid, f in (vst["features"] or {}).items():
            assert f.shape[0] == n, (lid, f.shape)
            pr.add(f, 0)
        pr.add(vst["norm"], 0)
        pr.add(vst["tokens"], 0)
        for lid in pool.layer_ids:
            pr.add(pool.k[lid], 0, PAGE)
            pr.add(pool.v[lid], 0, PAGE)
        for t in pool.page_aux.values():
            pr.add(t, 0, PAGE)
        pr.build()
        self.promotion = pr

    def capture(self, log=None) -> None:
        self._build_promotion()
        super().capture(log=log)
        if log:
            log(f"  leaf promotion: {self.promotion.table.shape[0]} tensors, {self.promotion.bytes / 1e6:.2f} MB per hit")

    def _decide_body(self, b: int, st: dict) -> None:
        from hibana.kernels.sampled_verify import verify_candidates
        vst = self.vg._st[b]
        s, n = self.s, self.vg.rows
        logits = vst["logits"][:n].view(1, n, -1)
        values, index = logits.topk(SAMPLED_CANDIDATES, dim=-1)
        y = st["y"]
        alts = vst["alts"]
        accepted, correction, flags, fit, leaf = verify_candidates(values, index, y, st["params"], st["rng"], st["q"],
                                                                   st["support"], alts=alts, leaves1=self.leaves1)
        hit1 = (leaf >= 0) & (leaf < self.leaves1)
        hit2 = leaf >= self.leaves1
        alt = alts.gather(1, leaf.clamp(min=0).unsqueeze(1)).squeeze(1)
        y[:, 0].copy_(torch.where(hit1, alt, y[:, 0]))  # an accepted pos-1 leaf is token 1
        if self.k > 1:
            # hide the rejected chain's token 2 on a pos-1 hit; a pos-2 leaf is token 2
            y[:, 1].copy_(torch.where(hit1, torch.full_like(y[:, 1], -2), torch.where(hit2, alt, y[:, 1])))
        if self.k > 2:
            # hide the rejected chain's token 3 on a pos-2 hit
            y[:, 2].copy_(torch.where(hit2, torch.full_like(y[:, 2], -2), y[:, 2]))
        offsets = torch.arange(s, device=self.device).unsqueeze(0)
        drafted = torch.cat([y, y[:, -1:]], dim=1)
        st["z_s"].copy_(torch.where(offsets < accepted.unsqueeze(1), drafted, correction.unsqueeze(1)))
        st["flags_s"].copy_(flags)
        st["fit"].copy_(fit)
        # do not promote on an unfit row (host fallback verifies the main chain)
        safe_leaf = torch.where(fit != 0, leaf, torch.full_like(leaf, -1))
        st["leaf"].copy_(safe_leaf)
        self.leaf_hits_t.add_((safe_leaf >= 0).to(torch.int64))
        self.leaf1_hits_t.add_(((safe_leaf >= 0) & (safe_leaf < self.leaves1)).to(torch.int64))
        self.leaf2_hits_t.add_((safe_leaf >= self.leaves1).to(torch.int64))
        self.promotion.run(st["leaf"], s, vst["pages"], self.leaves1)

    def _counts_body(self, b: int, st: dict, sampled: bool = False) -> None:
        super()._counts_body(b, st, sampled)

    def _writes_body(self, b: int, st: dict, commit: bool = True) -> None:
        vst = self.vg._st[b]
        s = self.s
        full = vst["features"]
        vst["features"] = {lid: f[:s] for lid, f in full.items()} if full else full
        try:
            super()._writes_body(b, st, commit)
        finally:
            vst["features"] = full
