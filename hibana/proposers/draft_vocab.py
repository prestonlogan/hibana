"""Reduced draft vocabulary: the ids a draft head may propose."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import torch


def draft_vocab(snapshot: Path, size: int, vocab_size: int) -> torch.Tensor:
    snap = Path(snapshot)
    tekken_path = snap / "tekken.json"
    if tekken_path.is_file():
        tj = json.loads(tekken_path.read_text())
        num_spec = int(tj["config"]["default_num_special_tokens"])
        vocab = tj["vocab"]
        base_ids = list(range(min(num_spec + 256, vocab_size)))
        ascii_ids, other_ids = [], []
        for entry in vocab[256:]:
            tid = int(entry["rank"]) + num_spec
            if tid >= vocab_size:
                continue
            raw = base64.b64decode(entry["token_bytes"])
            if all(9 <= b <= 126 for b in raw):
                ascii_ids.append(tid)
            else:
                other_ids.append(tid)
        rem = max(0, size - len(base_ids))
        n_ascii = min(len(ascii_ids), (rem * 3) // 4)
        chosen = base_ids + ascii_ids[:n_ascii] + other_ids[:rem - n_ascii]
        return torch.tensor(sorted(set(chosen))[:size], dtype=torch.int64)
    tok = json.loads((snap / "tokenizer.json").read_text())
    specials = [a["id"] for a in tok.get("added_tokens", []) if a["id"] < vocab_size]
    ranked = list(dict.fromkeys(specials + list(range(vocab_size))))
    return torch.tensor(sorted(ranked[:size]), dtype=torch.int64)
