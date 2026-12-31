"""Pinned GLM-5.4-NVFP4 + DFlash2 geometry and checkpoint metadata (torch-free)."""

from __future__ import annotations

MODEL_ID = "RadixArk/GLM-5.4-NVFP4"
MODEL_REVISION = "846b0582a7c70ddbfc435c6f4a974833139c2c97"
MODEL_CACHE_KEY = "models--RadixArk--GLM-5.4-NVFP4"
MODEL_ARCHITECTURE = "GlmLoopForConditionalGeneration"

DRAFT_PINS = {
    "dflash2": ("Inferact/GLM-5.4-DFlash2", "0d3d1fac54db32ef609e4f1c57f97fec4a4cf74a"),
}

HIDDEN_SIZE = 6144
INTERMEDIATE_SIZE = 12288
NUM_LAYERS = 78
LAYER_TYPES = tuple("full_attention" for _ in range(NUM_LAYERS))
NUM_ATTENTION_HEADS = 64
NUM_KV_HEADS = 1
HEAD_DIM = 256
VOCAB_SIZE = 154880
RMS_NORM_EPS = 1e-5
MAX_POSITION_EMBEDDINGS = 32768
NVFP4_GROUP_SIZE = 16

NUM_EXPERTS = 256
EXPERTS_PER_TOKEN = 8
MOE_INTERMEDIATE_SIZE = 2048
SHARED_EXPERT_INTERMEDIATE_SIZE = 2048
ROUTED_SCALING_FACTOR = 2.5

INDEXER_BUDGET = 2048
INDEXER_N_HEADS = 32
INDEXER_HEAD_DIM = 128

PREFILL_CHUNK = 8192
SOLO_PREFILL_CHUNK = 8192
WEIGHT_LOAD_PEAK_BYTES = 108 * 2**30
STOP_TOKEN_IDS = (154820, 154827, 154829)


def build_target():
    """Create the shared target descriptor after Hibana has defined Target."""
    from hibana.target import Target
    from hibana.v1.models.glm54 import chat

    return Target(
        name="glm54", family="glm54",
        model_id=MODEL_ID, model_revision=MODEL_REVISION, model_cache_key=MODEL_CACHE_KEY,
        architecture=MODEL_ARCHITECTURE, hidden_size=HIDDEN_SIZE, intermediate_size=INTERMEDIATE_SIZE,
        num_layers=NUM_LAYERS, layer_types=LAYER_TYPES,
        num_attention_heads=NUM_ATTENTION_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM,
        partial_rotary_factor=0.25, rope_theta=8_000_000.0,
        linear_num_key_heads=0, linear_num_value_heads=0, linear_key_head_dim=0, linear_value_head_dim=0,
        linear_conv_kernel=0, vocab_size=VOCAB_SIZE, rms_norm_eps=RMS_NORM_EPS,
        max_position_embeddings=MAX_POSITION_EMBEDDINGS, nvfp4_group_size=NVFP4_GROUP_SIZE,
        weight_load_peak_bytes=WEIGHT_LOAD_PEAK_BYTES,
        prefill_chunk=PREFILL_CHUNK, solo_prefill_chunk=SOLO_PREFILL_CHUNK,
        num_experts=NUM_EXPERTS, experts_per_token=EXPERTS_PER_TOKEN,
        moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
        shared_expert_intermediate_size=SHARED_EXPERT_INTERMEDIATE_SIZE,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        indexer_budget=INDEXER_BUDGET, indexer_n_heads=INDEXER_N_HEADS, indexer_head_dim=INDEXER_HEAD_DIM,
        draft_pins=tuple((name, *pin) for name, pin in DRAFT_PINS.items()),
        stop_token_ids=STOP_TOKEN_IDS, chat_format=chat.FORMAT, kv_bytes_per_element=2,
        kv_formats=("fp8", "sim-bf16"), use_flashinfer=False,
        template_efforts=tuple(chat.EFFORTS.items()),
    )


def check_config(target, snap) -> dict:
    """Validate a GLM-5.4 snapshot's config.json against the pinned geometry."""
    import json

    cfg = json.loads((snap / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    expected = {
        "hidden_size": target.hidden_size,
        "intermediate_size": target.intermediate_size,
        "num_hidden_layers": target.num_layers,
        "num_attention_heads": target.num_attention_heads,
        "vocab_size": target.vocab_size,
        "rms_norm_eps": target.rms_norm_eps,
        "n_routed_experts": target.num_experts,
        "num_experts_per_tok": target.experts_per_token,
        "moe_intermediate_size": target.moe_intermediate_size,
        "index_topk": target.indexer_budget,
        "index_n_heads": target.indexer_n_heads,
        "index_head_dim": target.indexer_head_dim,
    }
    wrong = {k: (text.get(k), v) for k, v in expected.items() if text.get(k) != v}
    if wrong:
        raise ValueError(f"GLM-5.4 config.json mismatch at {snap}: {wrong}")
    return cfg
