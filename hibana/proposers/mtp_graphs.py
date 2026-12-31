"""Fixed-batch MTP graphs: single-step (FlashInfer) and monolithic full-k-step (Sparse MQA)."""

from __future__ import annotations

import torch

from hibana.engine import graph_set, sampling_rng
from hibana.engine.graphs import PinnedIndptrRing, capture_sizes, check_context_capacity
from hibana.engine.spec_graphs import _prefill_wrapper
from hibana.proposers.mtp import draft_outputs
from hibana.target import DEFAULT_TARGET


class _PinnedTensorRing:
    """Event-guarded pinned staging ring for non-blocking per-round H2D copies."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, slots: int = 4):
        with torch.inference_mode(False):
            self._bufs = [torch.zeros(shape, dtype=dtype, pin_memory=True) for _ in range(slots)]
        self._events = [torch.cuda.Event() for _ in range(slots)]
        self._in_use = [False] * slots
        self._next = 0

    def next_buf(self) -> tuple[int, torch.Tensor]:
        idx = self._next
        self._next = (idx + 1) % len(self._bufs)
        if self._in_use[idx] and not self._events[idx].query():
            self._events[idx].synchronize()
        return idx, self._bufs[idx]

    def copy_to(self, idx: int, dst: torch.Tensor) -> None:
        dst.copy_(self._bufs[idx], non_blocking=True)
        self._events[idx].record()
        self._in_use[idx] = True


class DraftGraphs:
    """One-row-per-request graphs for every step, or monolithic full-depth round graphs for Sparse MQA."""

    sparse_mqa = False  # the head attends with its own sparse kernels over the graph's index buffers: no FlashInfer plan

    def __init__(self, proposer, depths: dict[int, tuple[int, ...]] | None = None):
        self.proposer = proposer
        self.mtp = proposer.head
        self.target = getattr(proposer, 'target', DEFAULT_TARGET)
        self.device = proposer.context.device
        self.k = proposer.k
        self.max_context = proposer.context.max_context + proposer.k
        self.sizes = capture_sizes(proposer.context.max_batch)
        self.sparse_mqa = self.mtp.USES_SPARSE_MQA
        # past the head's indexer budget a second graph selects each row's pages on the device, as the target's graphs do
        self.variants = ("dense", "selecting") if self.sparse_mqa and self.max_context > self.mtp.index_topk else ("dense",)
        self._pool = torch.cuda.graph_pool_handle()
        self._ws = None if self.sparse_mqa else torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        self._st: dict[int, dict] = {}
        self._graphs: dict = {}  # by batch size; by (batch size, variant) for single-step sparse head
        self._round_graphs: dict[tuple[int, int, str], torch.cuda.CUDAGraph] = {}
        self._round_out: dict[tuple[int, int, str], dict] = {}
        self.round_depths: dict[int, tuple[int, ...]] | None = None
        self.max_round_depth: int = self.k
        if self.sparse_mqa and depths:
            rd = {int(d): tuple(sorted(set(bs))) for d, bs in depths.items() if int(d) >= 1 and bs}
            if rd:
                self.round_depths = rd
                self.max_round_depth = max(rd)
                self.sizes = tuple(sorted({b for bs in rd.values() for b in bs}))
        # plan() writes its schedule into the wrapper's pinned buffer and queues the copy to the device behind the
        # previous step's replay; the host plans every step of a round before the GPU reaches those copies, so with one
        # buffer a step could read a later step's schedule (it changes with the attended length). One pinned buffer per
        # step of a round (`run(step=)`), each reused only by the next round's same step, after the round's drafts ran.
        self._pinned: list[torch.Tensor] = []
        self._indptr_ring: PinnedIndptrRing | None = (
            PinnedIndptrRing(max(self.sizes) + 1) if (self.sparse_mqa and self.device.type == "cuda" and self.sizes) else None
        )
        self._shared_kv_indices: torch.Tensor | None = None
        self._shared_scores_scratch: torch.Tensor | None = None
        if self.sparse_mqa and self.sizes:
            max_b = max(self.sizes)
            self._shared_kv_indices = torch.zeros(max_b * self.max_context, dtype=torch.int32, device=self.device)
            if self.max_context > self.mtp.index_topk:
                cap_rows = max(1, (16 << 20) // (4 * max(1, self.max_context)))
                # Fit all rows of max_b in one chunk when <= 16 MiB (e.g. 16 x 36k = 2.3 MiB) to avoid 15+1 splits.
                chunk_rows = min(max_b, cap_rows)
                self._shared_scores_scratch = torch.empty((chunk_rows, self.max_context), dtype=torch.float32, device=self.device)

    def _copy_indptr(self, dst: torch.Tensor, counts: list[int]) -> None:
        ring = getattr(self, "_indptr_ring", None)
        if ring is None and dst.is_cuda:
            ring = self._indptr_ring = PinnedIndptrRing(len(counts) + 1)
        if ring is not None:
            ring.copy_counts(dst, counts)
            return
        indptr = torch.tensor([0] + list(torch.tensor(counts).cumsum(0).tolist()), dtype=torch.int32)
        dst[:len(counts) + 1].copy_(indptr, non_blocking=True)

    def _static(self, b: int) -> dict:
        d = self.device
        kv_indices = (
            self._shared_kv_indices[:b * self.max_context]
            if (self.sparse_mqa and self._shared_kv_indices is not None)
            else torch.zeros(b * self.max_context, dtype=torch.int32, device=d)
        )
        st = {
            "tokens": torch.zeros(b, dtype=torch.int64, device=d),
            "hidden": torch.zeros(b, self.mtp.hidden_width, dtype=torch.bfloat16, device=d),
            "positions": torch.zeros(b, dtype=torch.int64, device=d),
            "pages": torch.zeros(b, dtype=torch.int32, device=d),
            "qo_indptr": torch.arange(0, b + 1, dtype=torch.int32, device=d),
            "kv_indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
            "kv_indices": kv_indices,
            "last_page_len": torch.ones(b, dtype=torch.int32, device=d),
        }
        if self.sparse_mqa:
            from hibana.kernels.sparse_mqa import alloc_splitk_workspace, verify_splits

            sms = torch.cuda.get_device_properties(d).multi_processor_count if d.type == "cuda" else 1
            splits = verify_splits(b, sms, occupancy=1)  # MTP uses BF16 KV (1 CTA/SM)
            topk = self.mtp.index_topk
            st.update({
                "row_seq": torch.arange(b, dtype=torch.int32, device=d),
                "slots": torch.ones(b, dtype=torch.int32, device=d),
                "topk_out": torch.full((b, topk), -1, dtype=torch.int32, device=d),
                "scores_scratch": self._shared_scores_scratch,
                "splits": splits,
                "splitk_ws": alloc_splitk_workspace(b, splits, heads=self.mtp.num_heads, device=d),
            })
            if self.round_depths is not None:
                md = self.max_round_depth
                st.update({
                    "base_pos": torch.zeros(b, dtype=torch.int64, device=d),
                    "slot_mask": torch.ones(b, dtype=torch.bool, device=d),
                    "step_pages": torch.full((md, b), -1, dtype=torch.int32, device=d),
                })
                if self.proposer.sample:
                    sp = torch.zeros((b, 5), dtype=torch.float32, device=d)
                    sp[:, 0] = 1.0  # temperature > 0
                    sp[:, 2] = 1.0  # top_p
                    sp[:, 3] = 1.0  # greedy=True default
                    st.update({
                        "sample_params": sp,
                        "rng_base": torch.zeros((b, 2), dtype=torch.int64, device=d),
                        "rng_deltas": torch.stack([
                            torch.zeros(md, dtype=torch.int64, device=d),
                            torch.arange(md, dtype=torch.int64, device=d),
                        ], dim=1),
                        "params_ring": _PinnedTensorRing((b, 5), torch.float32) if d.type == "cuda" else None,
                        "rng_ring": _PinnedTensorRing((b, 2), torch.int64) if d.type == "cuda" else None,
                        "last_sampled": False,
                    })
            return st
        st["wrapper"] = _prefill_wrapper(self._ws, st)
        return st

    def _plan(self, st: dict, kv_all: list[torch.Tensor], step: int = 0) -> None:
        counts = [p.shape[0] for p in kv_all]
        check_context_capacity(counts, self.max_context)
        if self.sparse_mqa:  # no plan: the head's attention reads the graph's index buffers
            indices = kv_all[0] if len(kv_all) == 1 else torch.cat(kv_all)
            self._copy_indptr(st["kv_indptr"], counts)
            st["kv_indices"][:indices.shape[0]].copy_(indices)
            return
        wrapper = st["wrapper"]
        if not self._pinned:
            self._pinned.append(wrapper._pin_memory_int_workspace_buffer)
        while len(self._pinned) <= step:
            self._pinned.append(torch.empty_like(self._pinned[0], pin_memory=True))
        wrapper._pin_memory_int_workspace_buffer = self._pinned[step]
        b = len(kv_all)
        indptr = torch.tensor([0] + list(torch.tensor(counts).cumsum(0).tolist()), dtype=torch.int32)  # host: no sync in plan()
        pages = kv_all[0] if b == 1 else torch.cat(kv_all)  # plan() copies the pages into the graph's buffer itself
        self.mtp.attention.paged_prefill(st["wrapper"], torch.arange(0, b + 1, dtype=torch.int32), indptr, pages,
                                         torch.ones(b, dtype=torch.int32), causal=True, guard=False)  # graph-bound buffers

    def _forward(self, st: dict, variant: str = "dense"):
        """(hidden, argmax, confidence, candidates): with HIBANA_MTP_SAMPLE one head pass gives the candidates and the
        argmax their first, so greedy batches replay the same graph at the same cost."""
        mtp = self.mtp
        if self.sparse_mqa:
            mtp.bind_graph_buffers(
                kv_indices=st["kv_indices"],
                kv_indptr=st["kv_indptr"],
                row_seq=st["row_seq"],
                positions=st["positions"],
                max_len=self.max_context,
                selecting=(variant == "selecting"),
                scores_scratch=st["scores_scratch"],
                topk_out=st["topk_out"],
                splits=st["splits"],
                splitk_workspace=st["splitk_ws"],
                moe_slots=st["slots"],
            )
            d = mtp.forward_static(st["tokens"], st["hidden"], st["positions"], st["pages"])
        else:
            saved = mtp._attn
            mtp._attn = st["wrapper"]
            try:
                d = mtp.forward_static(st["tokens"], st["hidden"], st["positions"], st["pages"])
            finally:
                mtp._attn = saved
        p = self.proposer
        return d, *draft_outputs(mtp, d, p.with_confidence, p.sample_width if p.sample else 0)

    def _forward_round(self, st: dict, b: int, depth: int, variant: str) -> dict:
        """Execute all `depth` autoregressive MTP draft steps inside one CUDA graph."""
        from hibana.kernels.draft_selection import sampled_lattice

        mtp = self.mtp
        p = self.proposer
        width = p.sample_width if p.sample else 0
        tok = st["tokens"]
        hid = st["hidden"]
        base_pos = st["base_pos"]
        mask = st["slot_mask"]
        step_pages = st["step_pages"]
        drafts, confs, laws, supports = [], [], [], []
        for s in range(depth):
            pos_s = torch.where(mask, base_pos + s, -1)
            mtp.bind_graph_buffers(
                kv_indices=st["kv_indices"],
                kv_indptr=st["kv_indptr"],
                row_seq=st["row_seq"],
                positions=pos_s,
                max_len=self.max_context,
                selecting=(variant == "selecting"),
                scores_scratch=st["scores_scratch"],
                topk_out=st["topk_out"],
                splits=st["splits"],
                splitk_workspace=st["splitk_ws"],
                moe_slots=st["slots"],
            )
            hid = mtp.forward_static(tok, hid, pos_s, step_pages[s])
            tok_g, conf, cand = draft_outputs(mtp, hid, p.with_confidence, width)
            if p.sample:
                ids, vals = cand
                rng_s = st["rng_base"] + st["rng_deltas"][s]
                tok_s, law_s = sampled_lattice(
                    ids.view(b, 1, width),
                    vals.float().contiguous().view(b, 1, 1, width).expand(b, 1, width, width),
                    st["sample_params"],
                    rng_s,
                )
                tok = tok_s[:, 0]
                laws.append(law_s[:, 0])
                supports.append(ids)
            else:
                tok = tok_g
            drafts.append(tok)
            if p.with_confidence:
                confs.append(conf)
        out = {"drafts": torch.stack(drafts, dim=1)}
        if p.with_confidence:
            out["confidence"] = torch.stack(confs, dim=1)
        if p.sample:
            out["laws"] = torch.stack(laws, dim=1)
            out["supports"] = torch.stack(supports, dim=1)
        return out

    def capture(self, log=None) -> None:
        if self.round_depths is not None:
            by_b: dict[int, list[int]] = {}
            for depth, bs in self.round_depths.items():
                for b in bs:
                    by_b.setdefault(b, []).append(depth)
            # Capture largest (b, depth) first so smaller graphs reuse memory in self._pool.
            warmed_selecting = False
            for b in reversed(self.sizes):
                st = self._static(b)
                self._st[b] = st
                depths_b = sorted(by_b.get(b, ()), reverse=True)
                if not depths_b:
                    continue
                max_d = depths_b[0]
                st["base_pos"].fill_(1)
                st["slot_mask"].fill_(True)
                st["slots"].fill_(1)
                st["step_pages"][:max_d].fill_(-1)
                self._plan(st, [torch.zeros(max_d + 2, dtype=torch.int32, device=self.device) for _ in range(b)])
                for depth in depths_b:
                    for variant in self.variants:
                        def warm(d=depth, v=variant):
                            self._forward_round(st, b, d, v)
                            if v == "selecting" and not warmed_selecting:
                                self._forward_round(st, b, d, v)

                        def body(d=depth, v=variant):
                            self._round_out[(b, d, v)] = self._forward_round(st, b, d, v)

                        self._round_graphs[(b, depth, variant)] = graph_set.capture(self._pool, body, warmup=warm)
                        if variant == "selecting":
                            warmed_selecting = True
                if log:
                    log(f"  captured round draft graphs for batch {b}: depths {', '.join(map(str, sorted(depths_b)))}")
            return

        for b in self.sizes:
            st = self._static(b)
            self._plan(st, [torch.zeros(2, dtype=torch.int32, device=self.device) for _ in range(b)])

            if self.sparse_mqa:
                for variant in self.variants:
                    def body(v=variant):
                        h, tok, conf, cand = self._forward(st, variant=v)
                        st[("out_hidden", v)] = h
                        st[("out_argmax", v)] = tok
                        st[("out_confidence", v)] = conf
                        if cand is not None:
                            st[("out_ids", v)], st[("out_values", v)] = cand

                    self._graphs[(b, variant)] = graph_set.capture(
                        self._pool, body, warmup=lambda v=variant: self._forward(st, variant=v)
                    )
            else:
                def body():
                    st["out_hidden"], st["out_argmax"], st["out_confidence"], cand = self._forward(st)
                    if cand is not None:  # one graph for both: greedy batches leave the candidates unread
                        st["out_ids"], st["out_values"] = cand
                self._graphs[b] = graph_set.capture(self._pool, body, warmup=lambda: self._forward(st))
            self._st[b] = st
            if log:
                log(f"  captured draft graph for batch {b}")

    def pick(self, b: int) -> int:
        return graph_set.pick(self.sizes, b)

    def can_run_round(self, b: int, depth: int) -> bool:
        if self.round_depths is None or depth not in self.round_depths:
            return False
        bs = self.round_depths[depth]
        return bool(bs) and b <= bs[-1]

    def run_round(
        self,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        pages: torch.Tensor,
        full_kv: list[torch.Tensor],
        requests,
        depth: int,
        sampled: bool,
    ):
        """Execute all `depth` draft steps in a single CUDA graph replay (Sparse MQA)."""
        r = tokens.shape[0]
        size = graph_set.pick(self.round_depths[depth], r)
        st = self._st[size]
        real_counts = [int(p.shape[0]) for p in full_kv]
        check_context_capacity(real_counts, self.max_context)

        st["tokens"][:r].copy_(tokens)
        st["hidden"][:r].copy_(hidden)
        # Prefill MTP KV starts at pos 1, so full_kv[i] = cat([req.pages[1:L], draft_pages[i, :depth]]) has length
        # L - 1 + depth. At step s (0..depth-1), attending L + s keys requires position (L - 1) + s = base_pos + s.
        torch.sub(positions, 1, out=st["base_pos"][:r])
        st["step_pages"][:depth, :r].copy_(pages[:, :depth].t())

        if st.get("round_rows") != r:
            st["slots"][:r].fill_(1)
            st["slots"][r:].zero_()
            st["slot_mask"][:r].fill_(True)
            st["slot_mask"][r:].fill_(False)
            if size > r:
                st["tokens"][r:].zero_()
                st["hidden"][r:].zero_()
                st["base_pos"][r:].fill_(-1)
                st["step_pages"][:, r:].fill_(-1)
            st["round_rows"] = r

        indices = full_kv[0] if r == 1 else torch.cat(full_kv)
        self._copy_indptr(st["kv_indptr"], real_counts + [0] * (size - r))
        st["kv_indices"][:indices.shape[0]].copy_(indices)

        if self.proposer.sample:
            if sampled:
                width = self.proposer.sample_width
                p_idx, p_buf = st["params_ring"].next_buf()
                p_view = p_buf.numpy()
                for i, q in enumerate(requests):
                    qp = q.params
                    p_view[i, 0] = max(qp.temperature, 1e-6)
                    p_view[i, 1] = qp.top_k if 0 < qp.top_k < width else 0
                    p_view[i, 2] = qp.top_p
                    p_view[i, 3] = float(qp.greedy)
                    p_view[i, 4] = qp.min_p
                if size > r:
                    p_view[r:, 0] = 1.0
                    p_view[r:, 1] = 0.0
                    p_view[r:, 2] = 1.0
                    p_view[r:, 3] = 1.0
                    p_view[r:, 4] = 0.0
                st["params_ring"].copy_to(p_idx, st["sample_params"])

                r_idx, r_buf = st["rng_ring"].next_buf()
                r_view = r_buf.numpy()
                base_offs = sampling_rng.offsets(requests, sampling_rng.DRAFT)
                for i, (q, off) in enumerate(zip(requests, base_offs)):
                    r_view[i, 0] = q.rng_seed
                    r_view[i, 1] = off
                if size > r:
                    r_view[r:, :] = 0
                st["rng_ring"].copy_to(r_idx, st["rng_base"])
                st["last_sampled"] = True
            elif st.get("last_sampled", True):
                sp = st["sample_params"]
                sp.zero_()
                sp[:, 0] = 1.0
                sp[:, 2] = 1.0
                sp[:, 3] = 1.0
                st["last_sampled"] = False

        max_kv = max(real_counts, default=0)
        variant = "selecting" if ("selecting" in self.variants and max_kv > self.mtp.index_topk) else "dense"
        self._round_graphs[(size, depth, variant)].replay()
        out = self._round_out[(size, depth, variant)]
        drafts = out["drafts"][:r].clone()
        conf = out["confidence"][:r].clone() if self.proposer.with_confidence else None
        if sampled:
            return drafts, out["laws"][:r].clone(), out["supports"][:r].clone(), conf
        return drafts, None, None, conf

    def run(self, tokens: torch.Tensor, hidden: torch.Tensor, positions: torch.Tensor, pages: torch.Tensor, kv_all: list[torch.Tensor],
            step: int = 0):
        """One draft step (`step`: its index in the round, for the plan's pinned buffer)."""
        b = tokens.shape[0]
        size = self.pick(b)
        st = self._st[size]
        st["tokens"][:b].copy_(tokens)
        st["hidden"][:b].copy_(hidden)
        st["positions"][:b].copy_(positions)
        st["pages"][:b].copy_(pages)
        if self.sparse_mqa and st.get("slot_rows") != b:  # padded rows take slot 0: the router gives them no expert
            st["slots"][:b].fill_(1)
            st["slots"][b:].zero_()
            st["slot_rows"] = b
        if size > b:
            st["tokens"][b:].zero_()
            st["positions"][b:].zero_()
            st["pages"][b:].copy_(self.mtp.kv.pad_pages(size - b))  # distinct pages: rows writing one page race
        pad = [torch.zeros(2, dtype=torch.int32, device=self.device) for _ in range(size - b)]
        self._plan(st, list(kv_all) + pad, step)
        if self.sparse_mqa:
            max_kv = max((int(p.shape[0]) for p in kv_all), default=0)
            variant = "selecting" if ("selecting" in self.variants and max_kv > self.mtp.index_topk) else "dense"
            self._graphs[(size, variant)].replay()
            self._last = (size, variant)
            conf = st[("out_confidence", variant)]
            return (
                st[("out_hidden", variant)][:b],
                st[("out_argmax", variant)][:b],
                conf[:b] if conf is not None else None,
            )
        self._graphs[size].replay()
        self._last = size
        conf = st["out_confidence"]
        return st["out_hidden"][:b], st["out_argmax"][:b], conf[:b] if conf is not None else None

    def candidates(self, b: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The last replay's candidates (ids, logits) [b, r], borrowed until the next replay (HIBANA_MTP_SAMPLE)."""
        if isinstance(self._last, tuple):
            size, variant = self._last
            st = self._st[size]
            return st[("out_ids", variant)][:b], st[("out_values", variant)][:b]
        st = self._st[self._last]
        return st["out_ids"][:b], st["out_values"][:b]

    @torch.inference_mode()
    def time_round(self, b: int, depth: int, context: int, rounds: int = 7) -> float:
        """Median ms of drafting `depth` steps for batch bucket `b` at `context` cached tokens."""
        kv_len = min(self.max_context, max(depth + 1, context + depth))
        vocab = self.target.vocab_size
        low = min(1000, vocab // 4)
        num_pages = self.mtp.kv.num_pages
        def _kv_pages(count: int) -> list[torch.Tensor]:
            if num_pages > 1:
                avail = num_pages - 1
                return [((i * kv_len + torch.arange(kv_len, dtype=torch.int32, device=self.device)) % avail) + 1 for i in range(count)]
            return [torch.zeros(kv_len, dtype=torch.int32, device=self.device) for _ in range(count)]

        gen = torch.Generator(device=self.device).manual_seed(b * 97 + depth)
        if self.round_depths is not None:
            variant = "selecting" if ("selecting" in self.variants and kv_len > self.mtp.index_topk) else "dense"
            graph = self._round_graphs.get((b, depth, variant)) if (depth in self.round_depths and b in self._st) else None
            if graph is not None:
                st = self._st[b]
                st["tokens"].copy_(torch.randint(low, vocab, (b,), device=self.device, generator=gen))
                st["hidden"].normal_(0.0, 0.1, generator=gen)
                st["base_pos"].fill_(kv_len - depth)
                st["slot_mask"].fill_(True)
                st["slots"].fill_(1)
                st["step_pages"][:depth].fill_(-1)
                st["round_rows"] = b
                self._plan(st, _kv_pages(b))
                return graph_set.time_replay(graph, rounds)
            if not self._graphs:
                raise KeyError(f"no round draft graph captured for batch={b}, depth={depth}, variant={variant}")
        size = self.pick(b)
        st = self._st[size]
        st["tokens"].copy_(torch.randint(low, vocab, (size,), device=self.device, generator=gen))
        st["hidden"].normal_(0.0, 0.1, generator=gen)
        st["positions"].fill_(kv_len - 1)
        st["pages"].copy_(self.mtp.kv.pad_pages(size))
        if self.sparse_mqa:
            st["slots"].fill_(1)
            st["slot_rows"] = size
            variant = "selecting" if ("selecting" in self.variants and kv_len > self.mtp.index_topk) else "dense"
            self._plan(st, _kv_pages(size), 0)
            return depth * graph_set.time_replay(self._graphs[(size, variant)], rounds)
        self._plan(st, _kv_pages(size), 0)
        return depth * graph_set.time_replay(self._graphs[size], rounds)
