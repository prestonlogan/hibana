"""The captured target steps: one token a request (`DecodeGraphs`) and one verified block a request (`VerifyGraphs`).

Each has a graph where every row attends to its whole sequence and one that selects through the indexer. A batch pads to
the next captured size: padded rows use state slot 0, attend to page 0 and write the pool's padding pages."""

from __future__ import annotations

import torch

from hibana.engine import graph_set
from hibana.engine.context import ForwardContext
from hibana.engine.contracts import FeatureRequest
from hibana.engine.graphs import capture_sizes, check_context_capacity
from hibana.engine.upload import upload


class _Graphs:
    rows = 1  # a sequence's rows

    def __init__(self, executor, sizes: tuple[int, ...], max_context: int):
        self.ex, self.device, self.sizes, self.max_context = executor, executor.device, sizes, max_context
        self.variants = executor.extras.variants
        self._pool = torch.cuda.graph_pool_handle()
        self._st: dict[int, dict] = {}
        self._graphs: dict[tuple[int, str], torch.cuda.CUDAGraph] = {}

    def _context(self, b: int, st: dict, extras) -> ForwardContext:
        raise NotImplementedError

    def _outputs(self, model, norm: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """What a replay returns, one row a token."""
        raise NotImplementedError

    def capture(self, log=None) -> None:
        model, d = self.ex.model, self.device
        for b in self.sizes:
            n = b * self.rows
            st = self._st[b] = {"tokens": torch.zeros(n, dtype=torch.int64, device=d), "positions": torch.zeros(n, dtype=torch.int64, device=d),
                                "pages": torch.zeros(n, dtype=torch.int32, device=d), "slots": torch.zeros(b, dtype=torch.int32, device=d),
                                "indptr": torch.zeros(b + 1, dtype=torch.int32, device=d),
                                "table": torch.zeros(b * self.max_context, dtype=torch.int32, device=d)}
            row_seq = torch.arange(n, dtype=torch.int32, device=d) // self.rows
            self._attend(st, [torch.zeros(self.rows, dtype=torch.int32, device=d)] * b)
            for variant in self.variants:
                ctx = self._context(b, st, self.ex.extras.bind(self.ex.extras.buffers(n), st["table"], st["indptr"], row_seq,
                                                               self.max_context, sparse=variant == "selecting"))
                st[variant, "ctx"] = ctx  # the graph reads its tensors at every replay

                def body(ctx=ctx, variant=variant):
                    st[variant] = self._outputs(model, model.forward(st["tokens"], ctx)["norm"])
                self._graphs[b, variant] = graph_set.capture(self._pool, body)
            if log:
                log(f"  captured graphs of {self.rows} rows for batch {b}")

    def pick(self, b: int) -> int:
        return graph_set.pick(self.sizes, b)

    def _attend(self, st: dict, attended: list[torch.Tensor]) -> None:
        """Each sequence's pages, one sequence after another."""
        counts = [p.shape[0] for p in attended]
        check_context_capacity(counts, self.max_context)
        torch.cat(attended, out=st["table"][:sum(counts)])
        st["indptr"].copy_(upload([0, *torch.tensor(counts).cumsum(0).tolist()], torch.int32, self.device))

    def _replay(self, tokens, positions, slots, pages, attended: list[torch.Tensor], variant: str):
        """`_outputs` of the real rows: the graph's buffers, valid until its next replay."""
        n, size = tokens.shape[0], self.pick(slots.shape[0])
        st = self._st[size]
        for name, value in (("tokens", tokens), ("positions", positions), ("slots", slots), ("pages", pages)):
            st[name][:value.shape[0]].copy_(value)
            st[name][value.shape[0]:].zero_()
        pad = size - slots.shape[0]
        if pad:
            st["pages"][n:].copy_(self.ex.kv_pool.pad_pages(pad * self.rows))
        self._attend(st, list(attended) + [torch.zeros(self.rows, dtype=torch.int32, device=self.device)] * pad)
        self._graphs[size, variant].replay()
        return tuple(t[:n] for t in st[variant])


class DecodeGraphs(_Graphs):
    def __init__(self, executor):
        super().__init__(executor, capture_sizes(executor.max_batch), executor.max_context)

    def _context(self, b: int, st: dict, extras) -> ForwardContext:
        return ForwardContext(mode="decode", kv_pool=self.ex.kv_pool, state_pool=self.ex.state_pool, positions=st["positions"],
                              slots=st["slots"], out_pages=st["pages"], batch_size=b, extras=extras)

    def _outputs(self, model, norm):
        return norm, model.logits(norm)

    def run(self, tokens, positions, slots, out_pages, pages, *, return_features=False, side=None, variant="dense",
            rope_positions=None):
        """`rope_positions` are unused: no layer of this model has a positional encoding."""
        packed = upload([tokens, positions, slots], torch.int64, self.device)
        norm, logits = self._replay(packed[0], packed[1], packed[2], out_pages, pages, variant)
        return (logits, {"norm": norm}) if return_features else logits


class VerifyGraphs(_Graphs):
    def __init__(self, spec, depth: int, sizes: tuple[int, ...]):
        self.spec, self.rows, self.s_len = spec, depth + 1, depth + 1
        super().__init__(spec.ex, sizes, spec.ex.max_context + depth)

    def _context(self, b: int, st: dict, extras) -> ForwardContext:
        return self.spec.context(b, self.rows, st["positions"], st["slots"], st["pages"], extras)

    def _outputs(self, model, norm):
        return norm, *shortlist(model, norm)

    def run(self, tokens, positions, slots, pages, attended, variant: str):
        return self._replay(tokens, positions, slots, pages, attended, variant)


def shortlist(model, norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The output head's candidates (`Bf16Linear.shortlist`), their logits and each row's best token."""
    ids, logits = model.lm_head.shortlist(norm)
    return ids, logits, ids.gather(1, logits.argmax(-1, keepdim=True)).squeeze(1)


def verify_context(executor, features: FeatureRequest, b: int, rows: int, positions, slots, pages, extras, replay: dict, conv: dict) -> ForwardContext:
    """`b` sequences of `rows` each, from committed state that stays as it is: what each row fed the recurrence goes to
    `replay` and the convolution windows to `conv`."""
    return ForwardContext(
        feature_request=features, mode="verify", kv_pool=executor.kv_pool, state_pool=executor.state_pool, positions=positions,
        pages=pages, seq_len=b * rows, cu_seqlens=torch.arange(0, b * rows + 1, rows, dtype=torch.int32, device=executor.device), seq_slots=slots,
        seq_prefix_lens=[0] * b, seq_lens=[rows] * b, verify_steps=rows,
        verify_replay=replay, verify_conv_windows=conv, extras=extras)
