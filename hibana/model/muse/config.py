# SPDX-License-Identifier: Apache-2.0
"""Pinned Muse-Glimmer-1.5-30B checkpoint and geometry (Meta's quantization-aware-trained NVFP4 release).

A dense decoder without recurrent layers: three sliding-window layers with RoPE, then one full layer without positions,
thirteen times. The FFN is NVFP4 on both sides; the attention projections, embedding and vocabulary head are NVFP4
weights under BF16 activations.
"""

from __future__ import annotations

import json
from pathlib import Path

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
MODEL_REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
MODEL_CACHE_KEY = "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4"
MODEL_ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
PREFIX = "model.language_model"

# Meta's DFlash2 draft: five sliding-window layers in NVFP4 (BF16 activations), a block of 16
DRAFT_PINS = {"dflash2": ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "29586efd3008f8df8f0c6fd573ec283e3cd85e43")}
# The pinned draft's acceptance calibration, as in model/qwen38_config.py: 3,743 drafted positions of eight prompts, exact
# greedy; AUC 0.88 on the seven prompts left out, predicting 0.70 where 0.68 were accepted.
DRAFT_CALIBRATION = {"dflash2": (1.0076, -0.3771, -0.6422, -0.1749)}

STOP_TOKEN_IDS = (200008, 200001)  # <|eot|>, <|end_of_text|>; <|eom|> ends a message, not the turn
# The template's efforts are low, medium, high and xhigh (its default)
TEMPLATE_EFFORTS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}

HIDDEN_SIZE = 6656
INTERMEDIATE_SIZE = 19968
NUM_LAYERS = 52
VOCAB_SIZE = 202_048
RMS_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8  # the norms on the sublayers' outputs
MAX_POSITION_EMBEDDINGS = 1_048_576

NUM_ATTENTION_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
ROPE_THETA = 500_000.0
SLIDING_WINDOW = 2048  # keys a sliding-window layer attends, the query's own included
LOCAL_LAYERS = tuple(i for i in range(NUM_LAYERS) if (i + 1) % 4)  # the others attend everything, without RoPE
QK_SCALE = 3.87  # the unit-RMS queries and keys' scores: QK_SCALE / sqrt(HEAD_DIM)
LOGIT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0
NVFP4_GROUP_SIZE = 16

# Resident weights: 14.9 GB of NVFP4 and the embedding as BF16 (2.7 GB); the load stages a layer at a time
WEIGHT_LOAD_PEAK_BYTES = 20 * 2**30
PREFILL_CHUNK = 2048
# Rows a weight-only product takes at once, by its input width: a prefill chunk's activations past the L2 cache slow it
# (one GB10, 2,048 rows of [8704, 6656]: 4.6 ms whole, 2.9 in halves; the draft's [6656, 33280]: 21.9 and 11.5 in quarters)
PRODUCT_ROWS = {6656: 1024, 33280: 512}

EXPECTED = {
    "hidden_size": HIDDEN_SIZE, "intermediate_size": INTERMEDIATE_SIZE, "num_hidden_layers": NUM_LAYERS, "vocab_size": VOCAB_SIZE,
    "num_attention_heads": NUM_ATTENTION_HEADS, "num_key_value_heads": NUM_KV_HEADS, "head_dim": HEAD_DIM,
    "rms_norm_eps": RMS_NORM_EPS, "post_norm_eps": POST_NORM_EPS, "sliding_window": SLIDING_WINDOW,
    "qk_scale_factor": QK_SCALE, "output_multiplier": LOGIT_MULTIPLIER, "final_logit_softcapping": LOGIT_SOFTCAP,
    "hidden_activation": "silu", "attention_bias": False, "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
    "layer_types": ["sliding_attention" if i in LOCAL_LAYERS else "full_attention" for i in range(NUM_LAYERS)],
    "layer_rope_theta": [ROPE_THETA if i in LOCAL_LAYERS else 0 for i in range(NUM_LAYERS)],
}


def check_config(target, snap: Path) -> dict:
    """config.json of the snapshot, after checking its text model against the pinned geometry; raises on a mismatch."""
    cfg = json.loads((snap / "config.json").read_text())
    text = cfg["text_config"]
    wrong = {k: (text.get(k), v) for k, v in EXPECTED.items() if text.get(k) != v}
    if cfg["architectures"] != [target.architecture] or wrong:
        raise ValueError(f"unexpected model config: arch={cfg['architectures']} mismatches={wrong}")
    return cfg
