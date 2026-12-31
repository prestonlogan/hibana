"""The drafter's CUDA graphs: every step of a round in one, or one step at a time, and the K/V of accepted rows."""

from __future__ import annotations

import torch

from hibana.engine import graph_set
from hibana.engine.graphs import check_context_capacity
from hibana.engine.upload import upload
from hibana.kernels.draft_selection import sampled_lattice
from hibana.v1.models.nemochonk.target.kernels import nemochonk_ops

TABLE = 8192  # tokens the short-context attention takes; past them each step is planned and replayed alone
SPLITS = 8
KV_ROWS = 8  # the most accepted rows a graph writes


class ShortAttention:
    """Attention that reads each row's pages from a table on the device, so nothing is planned between steps."""

    def __init__(self, table: torch.Tensor, lengths: torch.Tensor, scratch: tuple):
        self.table, self.lengths, self.scratch = table, lengths, scratch

    def run(self, q: torch.Tensor, kv) -> torch.Tensor:
        k, v = (t.view(-1, q.shape[-1]) for t in kv)
        return nemochonk_ops.mqa_decode(q, k, v, self.table, self.lengths, *self.scratch, q.shape[-1] ** -0.5)


class DraftGraphs:
    def __init__(self, layer, head, max_context: int, depths: dict[int, int]):
        """`depths`: how deep each batch size drafts. A single request's sampled draft runs a step at a time."""
        self.layer, self.head, self.device, self.max_context = layer, head, layer.device, max_context
        self.sizes = tuple(sorted(b for b, depth in depths.items() if depth))
        self.pairs = sorted({(b, depth) for b, depth in depths.items() if depth} | {(1, 1)})
        self._pool = torch.cuda.graph_pool_handle()
        self._workspace = torch.empty(128 * 2**20, dtype=torch.uint8, device=self.device)
        self._short: dict[tuple[int, int], dict] = {}  # (batch, depth)
        self._long: dict[int, dict] = {}  # one step
        self._kv: dict[int, tuple] = {}  # rows -> graph and its inputs
        # Planning writes a pinned buffer whose copy waits behind the queued steps, so each step of a round has its own.
        self._pinned: list[torch.Tensor] = []

    def _buffers(self, b: int, depth: int) -> dict:
        d = self.device
        return {"tokens": torch.zeros(b, dtype=torch.int64, device=d),
                "hidden": torch.zeros((b, self.layer.width), dtype=torch.bfloat16, device=d),
                "pages": torch.zeros((depth, b), dtype=torch.int32, device=d),
                "params": torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0]] * b, device=d),
                "rng": torch.zeros((depth, b, 2), dtype=torch.int64, device=d)}

    def _capture(self, st: dict, attention: list) -> None:
        def body():
            token, hidden, drafts, laws, supports = st["tokens"], st["hidden"], [], [], []
            for j, attend in enumerate(attention):
                hidden = self.layer.forward(token, hidden, st["pages"][j], attend)
                token, law, ids = draw(self.head, hidden, st["params"], st["rng"][j])
                drafts.append(token)
                laws.append(law)
                supports.append(ids)
            st["out"] = hidden, torch.stack(drafts, 1), torch.stack(laws, 1), torch.stack(supports, 1)
        st["graph"] = graph_set.capture(self._pool, body)
        st["attention"] = attention  # the graph reads its buffers at every replay

    def capture(self, log=None) -> None:
        heads, width, d = self.layer.heads, self.layer.head_dim, self.device
        for b in self.sizes:
            table = torch.zeros((b, TABLE), dtype=torch.int32, device=d)
            scratch = tuple(torch.empty((b, heads, SPLITS, *tail), device=d) for tail in ((width,), (), ()))
            for depth in (n for size, n in self.pairs if size == b):
                st = self._short[b, depth] = self._buffers(b, depth)
                st.update(table=table, lengths=torch.ones((depth, b), dtype=torch.int32, device=d))
                self._capture(st, [ShortAttention(table, st["lengths"][j], scratch) for j in range(depth)])
            st = self._long[b] = self._buffers(b, 1)
            import flashinfer

            st["planned"] = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self._workspace, "NHD", use_cuda_graph=True,
                qo_indptr_buf=torch.arange(b + 1, dtype=torch.int32, device=d),
                paged_kv_indptr_buf=torch.zeros(b + 1, dtype=torch.int32, device=d),
                paged_kv_indices_buf=torch.zeros(b * self.max_context, dtype=torch.int32, device=d),
                paged_kv_last_page_len_buf=torch.ones(b, dtype=torch.int32, device=d))
            self._plan(st, [torch.zeros(2, dtype=torch.int32, device=d)] * b, 0)
            self._capture(st, [st["planned"]])
            if log:
                log(f"  captured draft graphs for batch {b}")

        for n in range(1, KV_ROWS + 1):
            rows = (torch.zeros(n, dtype=torch.int64, device=d), torch.zeros((n, self.layer.width), dtype=torch.bfloat16, device=d),
                    self.layer.kv.pad_pages(n).clone())
            self._kv[n] = graph_set.capture(self._pool, lambda rows=rows: self.layer.write_kv(*rows)), rows

    def write_kv(self, *rows) -> None:
        """`MtpLayer.write_kv`, from the graph of as many rows when there is one."""
        if rows[0].shape[0] not in self._kv:
            return self.layer.write_kv(*rows)
        graph, inputs = self._kv[rows[0].shape[0]]
        for buffer, value in zip(inputs, rows):
            buffer.copy_(value)
        graph.replay()

    def _plan(self, st: dict, pages: list[torch.Tensor], step: int) -> None:
        check_context_capacity([p.shape[0] for p in pages], self.max_context)
        planned = st["planned"]
        if not self._pinned:
            self._pinned.append(planned._pin_memory_int_workspace_buffer)
        while len(self._pinned) <= step:
            self._pinned.append(torch.empty_like(self._pinned[0], pin_memory=True))
        planned._pin_memory_int_workspace_buffer = self._pinned[step]
        self.layer.plan(pages, planned)

    def one_graph(self, batch: int, depth: int, longest: int) -> bool:
        return longest <= TABLE and (graph_set.pick(self.sizes, batch), depth) in self._short

    def run(self, tokens, hidden, pages, attended: list[torch.Tensor], params, rng, step: int = 0):
        """Draft `pages.shape[0]` steps from `step` of the round. pages [steps, b]: where each step's row goes;
        attended[i]: request i's pages, its own rows included, of which this call's first step sees all but the later
        steps'. Returns the last hidden rows, the drafts [b, steps], their laws and supports [b, steps, CANDIDATES]: the
        graph's buffers, valid until its next replay."""
        steps, b = pages.shape
        size = graph_set.pick(self.sizes, b)
        longest = max(p.shape[0] for p in attended)
        st = self._short[size, steps] if self.one_graph(b, steps, longest) else self._long[size]
        for name, value in (("tokens", tokens), ("hidden", hidden), ("params", params)):
            st[name][:b].copy_(value)
        st["pages"][:, :b].copy_(pages)
        st["rng"][:, :b].copy_(rng)
        if size > b:  # padded rows write pages of their own: rows writing one page race
            st["tokens"][b:].zero_()
            st["pages"][:, b:].copy_(self.layer.kv.pad_pages(size - b))
            st["params"][b:, 3] = 1.0
        if "table" in st:
            for i, p in enumerate(attended):
                st["table"][i, :p.shape[0]].copy_(p)
            last = [p.shape[0] for p in attended]
            st["lengths"].copy_(upload([[n - steps + 1 + j for n in last] + [1] * (size - b) for j in range(steps)],
                                       torch.int32, self.device))
        else:
            self._plan(st, attended + [torch.zeros(2, dtype=torch.int32, device=self.device)] * (size - b), step)
        st["graph"].replay()
        return tuple(t[:b] for t in st["out"])


def draw(head, hidden: torch.Tensor, params: torch.Tensor, rng: torch.Tensor):
    """Each row's draft from its request's sampling law over the head's candidates (a greedy row: the best), that law
    and the candidates: what the verification tests the draft against."""
    ids, values = head.candidates(hidden)
    b, w = ids.shape
    token, law = sampled_lattice(ids.view(b, 1, w), values.contiguous().view(b, 1, 1, w).expand(b, 1, w, w), params, rng)
    return token[:, 0], law[:, 0], ids
