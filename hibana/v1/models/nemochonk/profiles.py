"""NemoChonk's v1 serving profile. The launcher reads this before importing torch."""

from __future__ import annotations

PROFILES = ("matched",)


def profile(name: str, **how) -> dict[str, str]:
    if name not in PROFILES:
        raise ValueError(f"the v1 nemochonk engine serves only the 'matched' profile, got {name!r}")
    return {
        # every draft is tested against the target's own law, so drafting never changes the output's distribution
        "HIBANA_ACCEPT_DEFAULT": "off",
        "HIBANA_ACCEPT_SOFT": "0",
        "HIBANA_DEVICE_ACCEPT": "0",
        "HIBANA_MTP_SAMPLE": "1",
        "HIBANA_SPEC": "8",  # the longest copied draft; depth.py says what a round verifies
        "HIBANA_MAX_BATCH": "4",
        "HIBANA_W3_DECODE": "0",
        "HIBANA_MOE_KEEP": "0",
        "HIBANA_MOE_BUDGET": "0",
        "HIBANA_SSM_STATE": "fp16_sr",
        "HIBANA_KV_FORMAT": "fp8",
        "HIBANA_SSD": "1",
        "HIBANA_STABLE_NUMERICS": "1",
    }
