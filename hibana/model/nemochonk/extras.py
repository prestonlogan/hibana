"""Side inputs for NemoChonk-Nano sparse DSA attention (dense <= 2048 tokens, selecting > 2048 tokens)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch


@dataclass
class NemochonkSideInputs:
    dsa_seqs: list | None = None
    dsa_table: torch.Tensor | None = None
    dsa_indptr: torch.Tensor | None = None
    dsa_row_seq: torch.Tensor | None = None
    dsa_cap: int = 0
    dsa_sparse: bool = False


class NemochonkExtras:
    def __init__(self, model):
        self.model = model
        self.device = model.device
        self.budget = model.target.indexer_budget  # 2048
        self.variants = ("dense", "selecting") if self.budget else ("dense",)

    def variant(self, seqs) -> str:
        dense = not self.budget or all(first + n <= self.budget for first, n, _ in seqs)
        return "dense" if dense else "selecting"

    def for_prefill(self, chunks) -> NemochonkSideInputs:
        return NemochonkSideInputs(dsa_seqs=[(start, n, pages) for _, start, n, pages in chunks])

    def for_decode(self, reqs, seqs) -> NemochonkSideInputs:
        return NemochonkSideInputs(dsa_seqs=seqs)

    def for_verify(self, reqs, drafts: torch.Tensor, seqs) -> NemochonkSideInputs:
        return NemochonkSideInputs(dsa_seqs=seqs)

    def buffers(self, rows: int) -> NemochonkSideInputs:
        return NemochonkSideInputs()

    def fill(self, side: NemochonkSideInputs, reqs, drafts: torch.Tensor | None, seqs, rows: int, columns=None) -> None:
        return None

    def bind_table(self, side: NemochonkSideInputs, table: torch.Tensor, indptr: torch.Tensor, row_seq: torch.Tensor,
                   capacity: int, *, sparse: bool) -> NemochonkSideInputs:
        return dataclasses.replace(side, dsa_table=table, dsa_indptr=indptr, dsa_row_seq=row_seq,
                                   dsa_cap=capacity, dsa_sparse=sparse)

    def selecting(self, side: NemochonkSideInputs, table: torch.Tensor, indptr: torch.Tensor, row_seq: torch.Tensor,
                  capacity: int) -> NemochonkSideInputs:
        return self.bind_table(side, table, indptr, row_seq, capacity, sparse=True)
