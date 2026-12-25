"""Fixed-batch MTP graphs, including the first pending-token draft step."""

from __future__ import annotations

import torch

from hibana.proposers.mtp import draft_outputs

from hibana.target import DEFAULT_TARGET
from hibana.engine import graph_set
from hibana.engine.graphs import capture_sizes, check_context_capacity
from hibana.engine.spec_graphs import _prefill_wrapper


class DraftGraphs:
    """One-row-per-request graphs for every step, including the pending input."""

    sparse_mqa = False  # the head attends with its own sparse kernels over the graph's index buffers: no FlashInfer plan

    def __init__(self, proposer):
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
        self._graphs: dict = {}  # by batch size; by (batch size, variant) for a sparse head
        # plan() writes its schedule into the wrapper's pinned buffer and queues the copy to the device behind the
        # previous step's replay; the host plans every step of a round before the GPU reaches those copies, so with one
        # buffer a step could read a later step's schedule (it changes with the attended length). One pinned buffer per
        # step of a round (`run(step=)`), each reused only by the next round's same step, after the round's drafts ran.
        self._pinned: list[torch.Tensor] = []

    def _static(self, b: int) -> dict:
        d = self.device
        st = {
            "tokens": torch.zeros(b, dtype=torch.int64, device=d),
            "hidden": torch.zeros(b, self.mtp.hidden_width, dtype=torch.bfloat16, device=d),
            "positions": torch.zeros(b, dtype=torch.int64, device=d),
            "pages": torch.zeros(b, dtype=torch.int32, device=d),
            "qo_indptr": torch.arange(0, b + 1, dtype=torch.int32, device=d),
            "kv_indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
            "kv_indices": torch.zeros(b * self.max_context, dtype=torch.int32, device=d),
            "last_page_len": torch.ones(b, dtype=torch.int32, device=d),
        }
        if self.sparse_mqa:
            from hibana.kernels.sparse_mqa import alloc_splitk_workspace, verify_splits

            sms = torch.cuda.get_device_properties(d).multi_processor_count if d.type == "cuda" else 1
            splits = verify_splits(b, sms)
            topk = self.mtp.index_topk
            scratch = None
            if self.max_context > topk:
                chunk_rows = max(1, min(b, (16 << 20) // (4 * max(1, self.max_context))))
                scratch = torch.empty((chunk_rows, self.max_context), dtype=torch.float32, device=d)
            st.update({
                "row_seq": torch.arange(b, dtype=torch.int32, device=d),
                "slots": torch.ones(b, dtype=torch.int32, device=d),
                "topk_out": torch.full((b, topk), -1, dtype=torch.int32, device=d),
                "scores_scratch": scratch,
                "splits": splits,
                "splitk_ws": alloc_splitk_workspace(b, splits, heads=self.mtp.num_heads, device=d),
            })
            return st
        st["wrapper"] = _prefill_wrapper(self._ws, st)
        return st

    def _plan(self, st: dict, kv_all: list[torch.Tensor], step: int = 0) -> None:
        check_context_capacity([p.shape[0] for p in kv_all], self.max_context)
        if self.sparse_mqa:  # no plan: the head's attention reads the graph's index buffers
            indptr = torch.tensor([0] + list(torch.tensor([p.shape[0] for p in kv_all]).cumsum(0).tolist()), dtype=torch.int32)
            indices = torch.cat(kv_all)
            st["kv_indptr"].copy_(indptr, non_blocking=True)
            st["kv_indices"][:indices.shape[0]].copy_(indices)
            return
        wrapper = st["wrapper"]
        if not self._pinned:
            self._pinned.append(wrapper._pin_memory_int_workspace_buffer)
        while len(self._pinned) <= step:
            self._pinned.append(torch.empty_like(self._pinned[0], pin_memory=True))
        wrapper._pin_memory_int_workspace_buffer = self._pinned[step]
        b = len(kv_all)
        indptr = torch.tensor([0] + list(torch.tensor([p.shape[0] for p in kv_all]).cumsum(0).tolist()), dtype=torch.int32)  # host: no sync in plan()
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

    def capture(self, log=None) -> None:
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
