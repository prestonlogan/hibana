"""Stand-ins for the SGLang helpers the vendored kernels call.

Capability checks for the CUDA paths shared by supported Blackwell devices.
"""

from __future__ import annotations

import contextlib
from functools import lru_cache

import torch


def supports_sm12x(device=None) -> bool:
    return torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))


def force_fallback(gate: str) -> bool:
    from hibana.engine.config import current
    return gate in current().force_fallback


@lru_cache(maxsize=1)
def is_arch_support_pdl() -> bool:
    # Programmatic dependent launch exists from Hopper on; GB10 is SM 12.1.
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 9


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 0 else 1


@contextlib.contextmanager
def device_context(device: torch.device):
    with torch.cuda.device(device.index):
        yield
