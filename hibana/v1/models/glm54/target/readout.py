"""Vocabulary-parallel target and DFlash2 output projection on a TP4 ring.

All four ranks call the same methods, including ranks without an LM-head
shard. Only rank 3 consumes the predictions. No collective leaves the
current stream, so both paths can be captured with the caller's CUDA graph.
"""

from __future__ import annotations

import torch
from safetensors import safe_open

from hibana.v1.models.glm54.target import fabric
from hibana.v1.models.glm54.draft import BLOCK_SIZE, proposal_logits
from hibana.v1.models.glm54.target.projections import linear
from hibana.v1.models.glm54.target.redistribute import OUTPUT_RANK, WORLD
from hibana.v1.models.glm54.target.weights import ShardReader

VOCAB = 154880
HIDDEN = 6144
_DRAFT_ROWS = BLOCK_SIZE - 1


class Readout:
    """Split contiguous vocabulary rows over ranks 2-3 or all four ranks."""

    def __init__(self, reader: ShardReader, parts: int):
        if parts not in (2, 4) or fabric.world_size() != WORLD:
            raise ValueError("Readout requires a four-rank group and 2 or 4 vocabulary shards")
        self.rank = fabric.rank()
        self.device = reader.device
        self.first = WORLD - parts
        self.rows = VOCAB // parts
        self.weight = None
        if self.rank < self.first:
            return
        self.start = (self.rank - self.first) * self.rows
        key = "lm_head.weight"
        # Stage-specific maps can omit this rank-3 parameter even when
        # the first checkpoint file is present on all hosts.
        path = reader.path / reader.files.get(key, "model-00001-of-00282.safetensors")
        with safe_open(path, framework="pt", device="cpu") as src:
            mapped = src.get_slice(key)
            if tuple(mapped.get_shape()) != (VOCAB, HIDDEN):
                raise ValueError("Unexpected GLM-5.4 LM head shape")
            local = mapped[self.start : self.start + self.rows]
            if local.dtype != torch.bfloat16:
                raise ValueError("Expected BF16 LM head")
            self.weight = reader._copy(local)

    def _argmax(self, local: torch.Tensor | None, n: int) -> torch.Tensor | None:
        if local is None:
            packet = torch.empty((2, n), device=self.device, dtype=torch.float32)
        else:
            # BF16 values and every token index below 2**24 are exactly
            # representable in FP32. Keep only two scalars per row per rank.
            value, index = local.max(dim=-1)
            packet = torch.stack((value.float(), index.float().add_(self.start)))
        gathered = fabric.all_gather(packet.flatten())
        if self.rank != OUTPUT_RANK:
            return None
        votes = gathered.view(WORLD, 2, n)[self.first :]
        # Both reductions return the first maximum. Vocabulary ranges are
        # consecutive in rank order, including when ranks 0 and 1 are idle.
        winner = votes[:, 0].argmax(0, keepdim=True)
        return votes[:, 1].gather(0, winner).squeeze(0).long()

    def greedy(self, normalized: torch.Tensor) -> torch.Tensor | None:
        """Return the full-vocabulary argmax as int64 [n] on rank 3."""
        if normalized.ndim != 2 or normalized.shape[1] != HIDDEN or normalized.dtype != torch.bfloat16:
            raise ValueError("Expected normalized BF16 target rows [n,6144]")
        local = linear(normalized, self.weight) if self.weight is not None else None
        return self._argmax(local, len(normalized))

    def _gather_logits(self, local: torch.Tensor | None, n: int) -> torch.Tensor | None:
        if local is None:
            local = torch.empty((n, self.rows), device=self.device, dtype=torch.bfloat16)
        logits = fabric.all_gather(local)
        if self.rank != OUTPUT_RANK:
            return None
        return logits[:, self.first * self.rows :].contiguous()

    def draft_logits(self, hidden: torch.Tensor | None, mode: str) -> torch.Tensor | None:
        """Project rank 3's draft rows and restore global logits before top-k."""
        if self.rank != OUTPUT_RANK:
            hidden = torch.empty((_DRAFT_ROWS, HIDDEN), device=self.device, dtype=torch.bfloat16)
        elif hidden is None or hidden.shape != (_DRAFT_ROWS, HIDDEN) or hidden.dtype != torch.bfloat16:
            raise ValueError("Expected normalized BF16 draft rows [7,6144] on rank 3")
        shared = fabric.share(hidden, OUTPUT_RANK)
        local = proposal_logits(shared, self.weight, mode=mode) if self.weight is not None else None
        # DFlash2 applies topk with a global ordering, then scores transitions
        # from predecessor IDs. Local topk would break ties differently.
        return self._gather_logits(local, _DRAFT_ROWS)
