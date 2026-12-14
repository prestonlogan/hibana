# SPDX-License-Identifier: Apache-2.0
"""Pinned FP8 Qwen4-35B-A3B checkpoint and geometry: Flash-Next's architecture at a smaller
size, served by the Flash-Next model code with block-FP8 routed experts."""

MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
MODEL_CACHE_KEY = "models--Qwen--Qwen4-35B-A3B-FP8"
MODEL_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
# The Jinja chat template and `tokenizers` vocabulary (the Qwen3.5 BPE) beside the checkpoint's Python encoder
TOKENIZER_DIR = "tokenizer-compat"
# The protocol tags its vocabulary marks special, decoded as text as in the Qwen3.8 vocabularies (same ids), so the
# reply parsers see them
TEXT_TOKENS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>")
# Its template's reasoning efforts are xhigh, high (the default), low and off (thinking off): low and medium ask for
# less than the default (as Nemotron's efficient reasoning), high for the default, xhigh and max for more.
TEMPLATE_EFFORTS = {"minimal": "low", "low": "low", "medium": "low", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
# Strictly FP8 or wider: no calibrated low-bit copies.
W3_REPO = W3_REVISION = None

HIDDEN_SIZE = 2048
NUM_LAYERS = 40
# Three Gated DeltaNet layers then one sparse-attention layer, ten times.
LAYER_TYPES = tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(NUM_LAYERS))
NUM_ATTENTION_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
LINEAR_NUM_VALUE_HEADS = 32
MAX_POSITION_EMBEDDINGS = 1_048_576

NUM_EXPERTS = 256
EXPERTS_PER_TOKEN = 8
MOE_INTERMEDIATE_SIZE = 512
SHARED_EXPERT_INTERMEDIATE_SIZE = 512
HC_LOWRANK = 256
PLE_EMBED_DIM = 2048
# The pinned dymoo DFlash2 draft: five sliding-window layers (2,048 tokens) reading target layers 19-35, a block of 8.
# The draft reads each tapped layer's output as the next layer's attention input (SGLang's Qwen4 capture), not
# Flash-Next's stream mean
DRAFT_FEATURES = "attn_input"
DRAFT_PINS = {
    "dflash2": ("dymoo/Qwen4-35B-A3B-DFlash2", "708b723b9230719d50621876677a5f0c99dd85eb"),
}

# Resident weights: FP8 experts, the FP8 trunk copies, embeddings and head, plus one layer's
# expert shards staged during the load.
WEIGHT_LOAD_PEAK_BYTES = 70 * 2**30
PREFILL_CHUNK = 4096
SOLO_PREFILL_CHUNK = 8192
