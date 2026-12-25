"""GLM-5.4 serving profile. The launcher reads this before importing torch."""

from __future__ import annotations

PROFILES = ("exact",)


def profile(name: str, *, experts: str = "nvfp4", tp: int = 4, proposer: str | None = "dflash2") -> dict[str, str]:
    """Return environment overrides for GLM-5.4 on four Sparks."""
    del experts, tp
    if name not in PROFILES:
        raise ValueError(f"GLM-5.4 supports only the 'exact' serving profile, got {name!r}")
    use_dflash = proposer != "none"
    return {
        "HIBANA_MAX_BATCH": "1",
        "HIBANA_SPEC": "7" if use_dflash else "0",
        "GLM54_LINEAR": "aligned",
        "GLM54_TP_O": "fp32",
        "GLM54_WINDOW": "ring",
        "GLM54_MOE": "hibana8",
        "GLM54_MLA": "consistent-window",
        "GLM54_ROUTER": "ordered",
        "GLM54_ROUTER_STORAGE": "packed",
        "GLM54_SHARED_MLP": "triton",
        "GLM54_ATTN_PROJ": "triton",
        "GLM54_ELEMENTWISE": "triton",
        "GLM54_GATE": "triton",
        "GLM54_INDEXER": "triton",
        # Adaptive verification changes how many rows the target checks. Acceptance stays exact.
        "GLM54_ADAPT": "4@50+5@40+6@30" if use_dflash else "off",
        # The two-stripe BF16 prefill reduction uses the fast TP4 RDMA ring.
        "GLM54_RDMA": "fast",
        "GLM54_PREFILL_BF16": "2",
        "GLM54_PREFILL_MOE": "grouped5",
        "GLM54_PREFILL_TMA": "1",
        "GLM54_PREFILL_TMA_UP": "1",
        "GLM54_PREFILL_SHARED": "1",
        "GLM54_PREFILL_ROUTER": "simt",
        "GLM54_PREFILL_OVERLAP": "qkv_norm",
        "GLM54_PREFILL_ATTN_STREAM": "1",
        "GLM54_PREFILL_TAIL": "join",
        "GLM54_PREFILL_FABRIC": "both",
        "GLM54_PREFILL_FABRIC_KIB": "1024",
        "GLM54_PREFILL_GROUP": "4096",
        "GLM54_PREFILL": "paired",
        "GLM54_PREFILL_SOFTMAX": "bf16",
        "GLM54_PREFILL_QUERY": "direct",
        "GLM54_PREFILL_MAPS": "1",
        "GLM54_PREFILL_VALUES": "shared-block",
        "GLM54_PREFILL_SCORES": "split-shift",
        "GLM54_PREFILL_LONG": "paired",
        "GLM54_PREFILL_STRIPES": "1",
    }
