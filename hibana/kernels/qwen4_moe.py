# SPDX-License-Identifier: Apache-2.0
"""SM120/121 Qwen4 SwiGLU NVFP4 routed MoE for 1..16 rows (`csrc/qwen4_moe.cu`)."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("csrc") / "qwen4_moe.cu"
MAX_ROWS = 16
_BUFFERS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_qwen4_moe_{revision}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


def _workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    buf = _BUFFERS.get(device)
    if buf is None:
        nbytes = _module().qwen4_moe_scratch_bytes(MAX_ROWS)
        scratch = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        counters = torch.zeros((64,), dtype=torch.int32, device=device)
        buf = (scratch, counters)
        _BUFFERS[device] = buf
    return buf


def qwen4_routed_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    gs1: torch.Tensor,
    gs2: torch.Tensor,
) -> torch.Tensor:
    """Routed NVFP4 SwiGLU MoE for Qwen4 (E=256, H=2048, I=512, M<=16, topk<=8)."""
    scratch, counters = _workspace(x.device)
    return _module().qwen4_routed_moe(
        x.contiguous(),
        ids.to(torch.int32).contiguous(),
        weights.to(torch.float32).contiguous(),
        w13,
        s13,
        w2,
        s2,
        alpha1,
        alpha2,
        gs1.reshape(1),
        gs2.reshape(1),
        scratch,
        counters,
    )
