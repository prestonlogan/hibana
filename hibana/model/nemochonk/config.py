"""Parse NemoChonk-Nano params.json and map its 72 consolidated sublayers onto 40 decoder blocks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_type: str  # "linear_attention" (GDP) or "full_attention" (DSA Sparse MQA)
    attn_sublayer: int  # consolidated sublayer index in layers.{sublayer}.*
    ffn_type: str  # "none", "dense", or "moe"
    ffn_sublayer: int | None  # consolidated sublayer index in layers.{sublayer}.* or None
    has_indexer: bool


def parse_block_specs(cfg: dict) -> list[BlockSpec]:
    pattern: str = cfg["hybrid_layer_pattern"]
    dsa_sharing = (cfg.get("dsa") or {}).get("sharing")
    sharing_list = dsa_sharing.split(",") if isinstance(dsa_sharing, str) else None
    specs: list[BlockSpec] = []
    i = 0
    while i < len(pattern):
        sym = pattern[i]
        if sym not in ("M", "*"):
            raise ValueError(f"unexpected mixer symbol {sym!r} at sublayer {i}")
        mixer = "full_attention" if sym == "*" else "linear_attention"
        attn_sub = i
        ffn_type = "none"
        ffn_sub = None
        if i + 1 < len(pattern) and pattern[i + 1] in ("-", "E"):
            ffn_type = "dense" if pattern[i + 1] == "-" else "moe"
            ffn_sub = (i + 1) if ffn_type == "dense" else attn_sub
            i += 2
        else:
            i += 1
        has_indexer = mixer == "full_attention" and (sharing_list is None or sharing_list[attn_sub] == "full")
        specs.append(BlockSpec(len(specs), mixer, attn_sub, ffn_type, ffn_sub, has_indexer))
    return specs


def check_config(target, snap: Path) -> dict:
    cfg = json.loads((snap / "params.json").read_text())
    specs = parse_block_specs(cfg)
    if len(specs) != target.num_layers:
        raise ValueError(f"expected {target.num_layers} blocks, got {len(specs)}")
    attn_ids = [s.block_idx for s in specs if s.mixer_type == "full_attention"]
    gdn_ids = [s.block_idx for s in specs if s.mixer_type == "linear_attention"]
    if attn_ids != target.attention_layer_ids or gdn_ids != target.gdn_layer_ids:
        raise ValueError(f"layer split mismatch: attn={attn_ids} vs {target.attention_layer_ids}")
    if cfg["dim"] != target.hidden_size or cfg["vocab_size"] != target.vocab_size:
        raise ValueError(f"dim/vocab mismatch: {cfg['dim']}/{cfg['vocab_size']}")
    return cfg
