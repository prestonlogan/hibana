"""The attention layers' side inputs: every sequence's pages in one table, and whether rows select from it."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

from hibana.engine.upload import upload


@dataclass
class SideInputs:
    table: torch.Tensor | None = None  # int32: the sequences' pages, one after another
    indptr: torch.Tensor | None = None  # where each sequence starts in `table`
    row_seq: torch.Tensor | None = None  # each row's sequence
    capacity: int = 0  # the longest sequence (a graph: the most it holds)
    sequences: int = 0
    sparse: bool = False  # past the indexer's budget: rows attend to the pages it selects
    static: bool = False  # a CUDA graph's buffers


class Extras:
    variants = ("dense", "selecting")

    def __init__(self, model):
        self.model, self.device = model, model.device
        self.budget = model.target.indexer_budget

    def variant(self, seqs) -> str:
        return "dense" if all(first + n <= self.budget for first, n, _ in seqs) else "selecting"

    def _side(self, seqs) -> SideInputs:
        indptr, rows = [0], []
        for i, (_, n, pages) in enumerate(seqs):
            indptr.append(indptr[-1] + int(pages.shape[0]))
            rows.extend((i,) * n)
        packed = upload(indptr + rows, torch.int32, self.device)
        return SideInputs(table=torch.cat([pages for _, _, pages in seqs]).to(torch.int32), indptr=packed[:len(indptr)],
                          row_seq=packed[len(indptr):], capacity=max(int(pages.shape[0]) for _, _, pages in seqs),
                          sequences=len(seqs), sparse=self.variant(seqs) == "selecting")

    def for_prefill(self, chunks) -> SideInputs:
        return self._side([(start, n, pages) for _, start, n, pages in chunks])

    def for_decode(self, reqs, seqs) -> SideInputs:
        return self._side(seqs)

    def for_verify(self, reqs, drafts: torch.Tensor, seqs) -> SideInputs:
        return self._side(seqs)

    def buffers(self, rows: int) -> SideInputs:
        return SideInputs(static=True)

    def fill(self, side: SideInputs, reqs, drafts: torch.Tensor | None, seqs, rows: int, columns=None) -> None:
        """Nothing: a graph reads its page table, which its plan writes."""

    def bind(self, side: SideInputs, table: torch.Tensor, indptr: torch.Tensor, row_seq: torch.Tensor, capacity: int, *,
             sparse: bool) -> SideInputs:
        return dataclasses.replace(side, table=table, indptr=indptr, row_seq=row_seq, capacity=capacity,
                                   sequences=indptr.numel() - 1, sparse=sparse)
