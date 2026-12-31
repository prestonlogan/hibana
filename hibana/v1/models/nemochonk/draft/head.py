"""The drafter's output head: a 2-bit pass over the likeliest tokens, its best rescored by the target's own rows."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import torch

from hibana.kernels import w3
from hibana.v1.models.nemochonk.target.kernels import nemochonk_ops

TOKENS = 65536  # the ids it may draft
COLUMNS, RESCORED = 1024, 512  # the leading columns the first pass reads, and how many tokens it keeps
CANDIDATES = 16  # the tokens a draft is drawn from


def likely_tokens(snap: Path, vocab_size: int) -> torch.Tensor:
    """Sorted ids: the special and byte tokens, then by merge rank, three plain-ASCII tokens to one other."""
    tekken = json.loads((Path(snap) / "tekken.json").read_text())
    special = int(tekken["config"]["default_num_special_tokens"])
    always = list(range(special + 256))
    ascii_ids, others = [], []
    for entry in tekken["vocab"][256:]:
        token = int(entry["rank"]) + special
        if token < vocab_size:
            plain = all(9 <= b <= 126 for b in base64.b64decode(entry["token_bytes"]))
            (ascii_ids if plain else others).append(token)
    room = TOKENS - len(always)
    ascii_ids = ascii_ids[:room * 3 // 4]
    return torch.tensor(sorted({*always, *ascii_ids, *others[:room - len(ascii_ids)]}), dtype=torch.int64)


class DraftHead:
    def __init__(self, weight: torch.Tensor, ids: torch.Tensor):
        self.weight, self.count = weight, ids.numel()
        ids = ids.to(weight.device)
        self.ids = torch.cat([ids, ids[-1:].expand(-ids.numel() % 128)])  # the kernel tiles 128 rows
        self.first_pass = w3.pack(weight[self.ids, :COLUMNS], "lloyd2", fit_scales=True)

    @property
    def bytes(self) -> int:
        return self.first_pass.bytes

    def candidates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's CANDIDATES best tokens and their FP32 logits, best first."""
        scores = w3.w3_linear(x[:, :COLUMNS].contiguous(), self.first_pass)[:, :self.count]
        kept = self.ids[scores.topk(RESCORED, dim=-1).indices]
        values, order = nemochonk_ops.bf16_gather_dot(x, self.weight, kept).topk(CANDIDATES, dim=-1)
        return kept.gather(-1, order), values
