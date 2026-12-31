"""What the launcher knows about the v1 NemoChonk engine. No torch import: read before the engine starts."""

from __future__ import annotations

import json
from pathlib import Path

from hibana.v1.models.nemochonk.target import config

DEFAULTS = {
    "HIBANA_SERVICE": "hibana-nemochonk",
    "HIBANA_PORT": "30009",
    "HIBANA_PROFILE": "matched",
    "HIBANA_PROPOSER": "mtp",
    "HIBANA_VERIFY_STATE": "reconstruct",
    "HIBANA_DRAFT_HEAD": "w2",
}
LOAD_PEAK_KIB = config.WEIGHT_LOAD_PEAK_BYTES // 1024
REQUANTIZED = ("gdp5.safetensors", "mxfp6.safetensors")


def apply_defaults(values: dict[str, str], explicit: dict[str, str]) -> None:
    """Nothing depends on another setting."""


def problems(values: dict[str, str], tp: int = 1):
    """Why these settings cannot serve, one message each."""
    if tp != 1:
        yield "NemoChonk serves on one Spark"
    if values.get("HIBANA_SPEC") not in ("0", "8"):
        yield "the v1 nemochonk engine takes HIBANA_SPEC=8, or 0 for plain decode (HIBANA_SPEC_DEPTHS says how many drafts each batch size verifies)"
    if values.get("HIBANA_VERIFY_STATE") != "reconstruct":
        yield "the v1 nemochonk engine replays the accepted rows: HIBANA_VERIFY_STATE=reconstruct"
    if values.get("HIBANA_SSM_STATE") != "fp16_sr":
        yield "the v1 nemochonk engine keeps its recurrent state in FP16: HIBANA_SSM_STATE=fp16_sr"
    if values.get("HIBANA_ACCEPT_DEFAULT", "off") != "off" or float(values.get("HIBANA_ACCEPT_SOFT", "0")):
        yield "the v1 nemochonk engine accepts exactly (HIBANA_ACCEPT_DEFAULT=off, HIBANA_ACCEPT_SOFT=0)"
    unread = [k for k in ("HIBANA_NEMOCHONK_LM_HEAD", "HIBANA_NEMOCHONK_TRUNK") if k in values]
    if unread or any(values.get(k, "0") != "0" for k in ("HIBANA_W3_DECODE", "HIBANA_DEVICE_ACCEPT", "HIBANA_MOE_KEEP", "HIBANA_MOE_BUDGET")):
        yield ("the v1 nemochonk engine has its own weight copies and no expert sharing: leave HIBANA_NEMOCHONK_LM_HEAD, "
               "HIBANA_NEMOCHONK_TRUNK, HIBANA_W3_DECODE, HIBANA_DEVICE_ACCEPT, HIBANA_MOE_KEEP and HIBANA_MOE_BUDGET unset")
    root = values.get("HIBANA_NEMOCHONK_REQUANT_DIR")
    if root and (missing := [name for name in REQUANTIZED if not (Path(root).expanduser() / name).is_file()]):
        yield f"HIBANA_NEMOCHONK_REQUANT_DIR={root} has no {' or '.join(missing)}"
    elif root and _made_from_uncensored(Path(root).expanduser() / "mxfp6.safetensors") != (values.get("HIBANA_NEMOCHONK_UNCENSORED", "0") == "1"):
        yield (f"{root}/mxfp6.safetensors holds copies of the other checkpoint's weights: --uncensored takes "
               "mxfp6-uncensored.safetensors under that name, and the published model takes mxfp6.safetensors")


def _made_from_uncensored(path: Path) -> bool:
    with open(path, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return "uncensored_model" in header.get("__metadata__", {})
