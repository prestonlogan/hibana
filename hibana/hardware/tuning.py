"""Launch geometry for known GPUs. The RTX defaults are candidates for measurement."""

from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path

from hibana.engine.config import current
from hibana.hardware import rtx_pro_6000


@dataclass(frozen=True)
class KernelTuning:
    w3_scale: float = 1.0
    w3_splits: tuple[tuple[tuple[int, int, int], int], ...] = ()
    verify_attention: tuple[int, int] = (2, 12)
    verify_norm_blocks: int = 96
    qsa_splits: int = 8


GB10_TUNING = KernelTuning()


def rtx_tuning(sms: int, overrides: dict | None = None) -> KernelTuning:
    """Scale from GB10's 48 SMs. Overrides are absolute except the W3 scale."""
    if sms < 1:
        raise ValueError("RTX tuning needs a positive SM count")
    fields = overrides if overrides is not None else {}
    allowed = {"w3_scale", "w3_splits", "verify_attention", "verify_norm_blocks", "qsa_splits"}
    if not isinstance(fields, dict) or fields.keys() - allowed:
        raise ValueError("invalid RTX kernel tuning keys")
    scale = sms / 48
    w3_scale = fields.get("w3_scale", scale)
    if type(w3_scale) not in (float, int) or not math.isfinite(w3_scale) or not 0.25 <= w3_scale <= 16:
        raise ValueError("w3_scale must be between 0.25 and 16")
    attention = fields.get("verify_attention", [2, min(32, math.ceil(12 * scale))])
    if (not isinstance(attention, list) or len(attention) != 2
            or any(type(value) is not int for value in attention)
            or not 1 <= attention[0] <= attention[1] <= 32):
        raise ValueError("verify_attention must be [min, max] between 1 and 32")
    norm = fields.get("verify_norm_blocks", 2 * sms)
    qsa = fields.get("qsa_splits", min(32, math.ceil(8 * scale)))
    if type(norm) is not int or not 1 <= norm <= 4096:
        raise ValueError("verify_norm_blocks must be between 1 and 4096")
    if type(qsa) is not int or not 1 <= qsa <= 32:
        raise ValueError("qsa_splits must be between 1 and 32")
    splits = fields.get("w3_splits", {})
    if not isinstance(splits, dict):
        raise ValueError("w3_splits must map 'N,K,rows' to a split count")
    entries = []
    for key, value in splits.items():
        shape = tuple(int(part) for part in key.split(","))
        if (len(shape) != 3 or type(value) is not int or value not in (1, 2, 4, 8)
                or shape[0] < 128 or shape[0] % 128
                or shape[1] < 128 or shape[1] % (128 * value)
                or shape[2] not in (16, 32, 64)):
            raise ValueError(f"invalid W3 split override {key!r}: {value!r}")
        entries.append((shape, value))
    return KernelTuning(w3_scale, tuple(entries), tuple(attention), norm, qsa)


@cache
def _cuda_tuning(device, path: str | None) -> KernelTuning:
    import torch

    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != rtx_pro_6000.COMPUTE_CAPABILITY or props.name not in rtx_pro_6000.GPU_NAMES:
        return GB10_TUNING
    overrides = json.loads(Path(path).expanduser().read_text()) if path else None
    if path and not isinstance(overrides, dict):
        raise ValueError("RTX tuning JSON must contain an object")
    return rtx_tuning(props.multi_processor_count, overrides)


def tuning_for(device) -> KernelTuning:
    if getattr(device, "type", None) != "cuda":
        return GB10_TUNING
    return _cuda_tuning(device, current().rtx_tuning_file)
