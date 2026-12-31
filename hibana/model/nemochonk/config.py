# SPDX-License-Identifier: Apache-2.0
"""Pinned NemoChonk-Nano-95B-A7B-Preview checkpoint and geometry (Mistral params.json).

72 sublayers in `hybrid_layer_pattern` collapse into 40 decoder blocks: 32 GDP linear-attention blocks (`M`) and 8
Sparse MQA NoPE attention blocks (`*`), paired with 4 dense Clamped-ReLU^2 FFNs (`-`), 28 shortcut latent MXFP4
MoE FFNs (`E`), and 8 mixer-only blocks (`none`). Each block uses 3-stream wide residuals.
"""

from __future__ import annotations

import json
from pathlib import Path

MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
MODEL_REVISION = "b1522905ab5a177935eb6477c5c1be2e5473badd"
MODEL_CACHE_KEY = "models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
# The same checkpoint with 73 tensors edited so it seldom refuses (HIBANA_NEMOCHONK_UNCENSORED, by synthetic0x)
UNCENSORED_ID = "synthetic0x/NemoChonk-Nano-95B-A7B-Heretic"
UNCENSORED_REVISION = "10de1c683c072e9aa50965cd629faad8e1e76a1c"
MODEL_ARCHITECTURE = "MistralLarge5ForConditionalGeneration"
W3_REPO = "shadowpa0327/NemoChonk-Nano-95B-A7B-W3-GPTQ"
W3_REVISION = "04150d4b3e32aea675ce1ae85e7c25a083b72c81"  # GPTQ W3: 40 mixers + 28 MoE layers (14,336 experts) + LM head
# The container carries no codebook per expert: the import guesses lloyd or zero8 from code histograms, and this pins
# the guess at W3_REVISION (`nemochonk_w3_import.check_expert_codebooks`; empty: checked by nothing, with a warning).
W3_EXPERT_CODEBOOKS_SHA256 = "ce83d646585b2cf4de1afec6b1793a52f805be2a8fd1112f377a07cdce7b018c"

STOP_TOKEN_IDS = (2,)  # </s> in tekken.json
TEXT_TOKENS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")  # special tokens decoded for MistralParser
FIRST_TEXT_TOKEN = 1000  # ids below are Tekken's 1,000 special tokens
TEMPLATE_EFFORTS = {"minimal": "low", "low": "low", "medium": "low", "high": "high", "xhigh": "max", "max": "max"}

HIDDEN_SIZE, INTERMEDIATE_SIZE, VOCAB_SIZE, RMS_NORM_EPS, MAX_POSITION_EMBEDDINGS = 3072, 12288, 262_144, 1e-5, 1_048_576
HYBRID_LAYER_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_FFN_SYMBOLS = {"-": "dense", "E": "moe"}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split `hybrid_layer_pattern` into per-block `(layer_types, ffn_layer_types)`."""
    mixers, ffns = [], []
    for idx, ch in enumerate(pattern):
        if ch in _MIXER_SYMBOLS:
            mixers.append(_MIXER_SYMBOLS[ch])
            ffns.append("none")
        elif ch in _FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMBOLS[ch]
        else:
            raise ValueError(f"unexpected {ch!r} at position {idx} of hybrid_layer_pattern {pattern!r}")
    return tuple(mixers), tuple(ffns)


def blocks_of_sublayers(pattern: str) -> tuple[int, ...]:
    """Map each sublayer index in `pattern` (`0 .. len(pattern) - 1`) to its decoder block index."""
    blocks, block, has_ffn = [], -1, False
    for ch in pattern:
        if ch in _MIXER_SYMBOLS:
            block += 1
            has_ffn = False
        elif ch in _FFN_SYMBOLS and block >= 0 and not has_ffn:
            has_ffn = True
        else:
            raise ValueError(f"unexpected {ch!r} in hybrid_layer_pattern {pattern!r}")
        blocks.append(block)
    return tuple(blocks)


LAYER_TYPES, FFN_LAYER_TYPES = parse_hybrid_layer_pattern(HYBRID_LAYER_PATTERN)
SUBLAYER_BLOCKS = blocks_of_sublayers(HYBRID_LAYER_PATTERN)
NUM_LAYERS, NUM_SUBLAYERS = len(LAYER_TYPES), len(HYBRID_LAYER_PATTERN)

NUM_ATTENTION_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 1, 256
PACKED_KV_ROW_BYTES, PAGE_AUX_BYTES = 528, 132
INDEXER_BUDGET, INDEXER_N_HEADS, INDEXER_HEAD_DIM, INDEXER_NORM_EPS = 2048, 4, 128, 1e-6
LINEAR_NUM_KEY_HEADS, LINEAR_NUM_VALUE_HEADS = 24, 24
LINEAR_KEY_HEAD_DIM, LINEAR_VALUE_HEAD_DIM = 128, 64
LINEAR_CONV_KERNEL, LINEAR_NUM_HOUSEHOLDER = 4, 3
NUM_RESIDUAL_STREAMS, WIDE_RESIDUAL_MAX_FORGET = 3, 0.1
NUM_EXPERTS, EXPERTS_PER_TOKEN, MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE = 512, 10, 4096, 768
SHARED_EXPERT_INTERMEDIATE_SIZE, ROUTED_SCALING_FACTOR = 4096, 3.16
ACTIVATION_TANH_CLAMP_SCALE, NVFP4_GROUP_SIZE = 16.0, 32
MTP_LAYERS, MTP_PREFIX = 1, "mtp_"
WEIGHT_LOAD_PEAK_BYTES, PREFILL_CHUNK, SOLO_PREFILL_CHUNK = 74 * 2**30, 2048, 4096


def exact_arithmetic(cfg) -> bool:
    """The exact profile's arithmetic (HIBANA_STABLE_NUMERICS): FP32 GDP gates and stable prefill solve, and BF16
    routed latent projections over an nf12 trunk."""
    return cfg.stable_numerics


def _check_fields(got: dict, expected: dict, prefix: str, wrong: dict) -> None:
    for k, v in expected.items():
        if got.get(k) != v:
            wrong[f"{prefix}{k}"] = (got.get(k), v)


def check_config(target, snap: Path) -> dict:
    """Read and validate Mistral `params.json` against the pinned NemoChonk geometry."""
    cfg = json.loads((snap / "params.json").read_text())
    wrong: dict = {}
    _check_fields(cfg, {
        "dim": target.hidden_size, "hidden_dim": target.intermediate_size, "n_layers": NUM_SUBLAYERS,
        "n_heads": target.num_attention_heads, "n_kv_heads": target.num_kv_heads, "head_dim": target.head_dim,
        "norm_eps": target.rms_norm_eps, "vocab_size": target.vocab_size,
        "max_position_embeddings": target.max_position_embeddings, "hybrid_layer_pattern": HYBRID_LAYER_PATTERN,
        "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": ACTIVATION_TANH_CLAMP_SCALE, "tied_embeddings": False,
        "unemb_logits_in_fp32": True, "nope": "nope",
    }, "", wrong)

    gdp = cfg.get("gdp") or {}
    _check_fields(gdp, {
        "n_qk_heads": target.linear_num_key_heads, "n_v_heads": target.linear_num_value_heads,
        "qk_head_dim": target.linear_key_head_dim, "v_head_dim": target.linear_value_head_dim,
        "conv_kernel_size": target.linear_conv_kernel, "num_householder": target.linear_num_householder,
        "output_gate": "mamba2",
    }, "gdp.", wrong)
    decay = gdp.get("decay") or {}
    if decay.get("activation") != "softplus" or decay.get("lower_bound") is not None:
        wrong["gdp.decay"] = (decay, {"activation": "softplus", "lower_bound": None})

    _check_fields(cfg.get("dsa") or {}, {
        "topk": target.indexer_budget, "n_heads": target.indexer_n_heads, "head_dim": target.indexer_head_dim,
        "norm_eps": INDEXER_NORM_EPS, "fp8_indexer": True, "fp8_kv_cache": True,
    }, "dsa.", wrong)

    _check_fields(cfg.get("moe") or {}, {
        "num_experts": target.num_experts, "num_experts_per_tok": target.experts_per_token,
        "expert_hidden_dim": target.moe_intermediate_size, "expert_latent_dim": target.moe_latent_size,
        "num_shared_experts": 1, "routed_scale": target.routed_scaling_factor, "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score",
        "shortcut_moe_pos1": True, "expert_latent_rms_norm": True,
    }, "moe.", wrong)

    wr = (cfg.get("residual") or {}).get("wide_residual") or {}
    if wr.get("num_residuals") != NUM_RESIDUAL_STREAMS:
        wrong["residual.wide_residual.num_residuals"] = (wr.get("num_residuals"), NUM_RESIDUAL_STREAMS)
    if (wr.get("retention") or {}).get("max_forget") != WIDE_RESIDUAL_MAX_FORGET:
        wrong["residual.wide_residual.retention.max_forget"] = ((wr.get("retention") or {}).get("max_forget"), WIDE_RESIDUAL_MAX_FORGET)

    mtp = cfg.get("mtp") or {}
    if mtp.get("n_layers") != target.mtp_layers or mtp.get("norm_strategy") != "megatron" or not mtp.get("shortcut_moe"):
        wrong["mtp"] = (mtp, {"n_layers": target.mtp_layers, "norm_strategy": "megatron", "shortcut_moe": True})

    if wrong:
        raise ValueError(f"unexpected NemoChonk params.json: mismatches={wrong}")
    return cfg
