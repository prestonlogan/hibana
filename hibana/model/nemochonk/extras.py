"""NemoChonk per-forward side inputs for sparse/dense MQA and CUDA graph capture."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

from hibana.engine.upload import upload
from hibana.kernels.dsa_indexer import INDEX_TOPK
from hibana.kernels.sparse_mqa import alloc_splitk_workspace, verify_splits


@dataclass
class NemoChonkSideInputs:
    """Side inputs attached to `ctx.extras` for NemoChonk attention & indexer layers."""

    kv_indices: torch.Tensor | None = None
    kv_indptr: torch.Tensor | None = None
    row_seq: torch.Tensor | None = None
    max_len: int = 0
    selecting: bool = False
    topk_out: torch.Tensor | None = None
    scores_scratch: torch.Tensor | None = None
    splitk_workspace: tuple[torch.Tensor, torch.Tensor] | None = None
    splits: int = 0


class NemoChonkExtras:
    """Engine side-input builder and CUDA-graph workspace manager for NemoChonk."""

    variants = ("dense", "selecting")

    def __init__(self, model):
        t = model.target
        self.model, self.device = model, model.device
        self.topk = t.indexer_budget or INDEX_TOPK
        self.num_q_heads = t.num_attention_heads
        self._scores_scratch: torch.Tensor | None = None

    def variant(self, seqs) -> str:
        """Use 'dense' while every sequence's KV length fits within index_topk, else 'selecting'."""
        return "dense" if all(max(first + n, pages.shape[0]) <= self.topk for first, n, pages in seqs) else "selecting"

    def _side(self, seq_items: list[tuple[int, torch.Tensor]]) -> NemoChonkSideInputs:
        d = self.device
        kv_indices = torch.cat([p for _, p in seq_items]).to(device=d, dtype=torch.int32) if seq_items else torch.empty(0, dtype=torch.int32, device=d)
        indptr, row_vals, max_len = [0], [], 0
        for i, (n_q, pages) in enumerate(seq_items):
            plen = int(pages.shape[0])
            indptr.append(indptr[-1] + plen)
            max_len = max(max_len, plen)
            if n_q > 0:
                row_vals.extend((i,) * n_q)
        n_ind = len(indptr)
        packed = upload(indptr + row_vals, torch.int32, d)
        return NemoChonkSideInputs(
            kv_indices=kv_indices, kv_indptr=packed[:n_ind], row_seq=packed[n_ind:],
            max_len=max_len, selecting=max_len > self.topk,
        )

    def for_prefill(self, chunks) -> NemoChonkSideInputs:
        return self._side([(n, pages) for _, _, n, pages in chunks])

    def for_decode(self, reqs, seqs) -> NemoChonkSideInputs:
        return self._side([(n, pages) for _, n, pages in seqs])

    def for_verify(self, reqs, drafts: torch.Tensor, seqs) -> NemoChonkSideInputs:
        return self._side([(s_len, pages) for _, s_len, pages in seqs])

    def buffers(self, rows: int) -> NemoChonkSideInputs:
        """Pre-allocate static CUDA graph workspaces for `rows` query rows."""
        d = self.device
        sms = torch.cuda.get_device_properties(d).multi_processor_count if d.type == "cuda" else 1
        splits = verify_splits(rows, sms)
        ws = alloc_splitk_workspace(rows, splits, heads=self.num_q_heads, device=d) if d.type == "cuda" else None
        return NemoChonkSideInputs(topk_out=torch.full((rows, self.topk), -1, dtype=torch.int32, device=d), splitk_workspace=ws, splits=splits)

    def fill(self, side: NemoChonkSideInputs, reqs, drafts: torch.Tensor | None, seqs, rows: int, columns=None) -> None:
        return None

    def dense(self, side: NemoChonkSideInputs, kv_indices: torch.Tensor, kv_indptr: torch.Tensor, row_seq: torch.Tensor, capacity: int) -> NemoChonkSideInputs:
        return dataclasses.replace(side, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, max_len=capacity, selecting=False)

    def selecting(self, side: NemoChonkSideInputs, kv_indices: torch.Tensor, kv_indptr: torch.Tensor, row_seq: torch.Tensor, capacity: int) -> NemoChonkSideInputs:
        scratch = side.scores_scratch
        if capacity > self.topk:
            shared = self._scores_scratch
            if shared is None or shared.shape[1] < capacity:
                # Share one <=16 MiB scratch across all decode/verify graph buckets (replays never overlap).
                cap_rows = max(1, (16 << 20) // (4 * max(1, capacity)))
                shared = self._scores_scratch = torch.empty((cap_rows, capacity), dtype=torch.float32, device=self.device)
            scratch = side.scores_scratch = shared
        return dataclasses.replace(side, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, max_len=capacity, selecting=True, scores_scratch=scratch)
