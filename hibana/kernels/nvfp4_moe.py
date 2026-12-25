"""A MoE layer's routed NVFP4 experts for decode and verify calls of a few rows: `csrc/nvfp4_moe.cu`.

Two launches (`up`: gate|up, SiLU-mul and the intermediate's NVFP4 quantization; `down`) read each distinct expert of
the call once for all of its (row, k) pairs and return every pair's BF16 output; `flashnext_fused.moe_combine_pairs`
then sums them in slot order with the gated shared expert. Each step rounds as FlashInfer's CUTLASS fused MoE does
(TensorRT-LLM's expandInputRows, grouped GEMMs, doActivation, finalize), so the output is that path's bit for bit
(tests/gpu/test_flashnext_fused.py). The tensors are the layer's own (`MoeLayer`: w13 [up; gate], swizzled scales).
One extension serves every expert shape in SHAPES; the kernel picks its shape from x's hidden size and the expert
count. A shape added here needs its struct and its dispatch line in csrc/nvfp4_moe.cu."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("csrc") / "nvfp4_moe.cu"
_HEADER = _SRC.with_name("nvfp4.cuh")  # included by _SRC
MAX_ROWS = 40  # the kernel's own limit (csrc kMaxRows): its shared memory holds this many rows' pairs


@dataclass(frozen=True)
class Shape:
    """An expert geometry csrc/nvfp4_moe.cu is built for, and the decode/verify calls that take it."""
    experts: int
    hidden: int
    inter: int
    topk: int
    max_rows: int  # calls up to this many rows take the kernel (<= MAX_ROWS); past it the tuned CUTLASS tactic is faster


SHAPES = {
    "qwen4": Shape(256, 2048, 512, 8, 40),
    "qwen4-tp2": Shape(256, 2048, 256, 8, 40),
    "qwen4-tp4": Shape(256, 2048, 128, 8, 40),
    "flashnext": Shape(512, 2560, 640, 10, 7),
}
assert all(s.max_rows <= MAX_ROWS for s in SHAPES.values())


@lru_cache(maxsize=1)
def _module():
    from hibana.kernels.jit import load

    from hibana.hardware.gb10 import build_tag
    tag = build_tag()
    revision = hashlib.sha256(_SRC.read_bytes() + _HEADER.read_bytes()).hexdigest()[:16]
    # FlashInfer's JIT flags: the epilogue's exp, division and flush to zero compile as TensorRT-LLM's do
    return load(name=f"hibana_nvfp4_moe_{revision}_{tag}", sources=[str(_SRC)], extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=False)


def supports(w13: torch.Tensor, w2: torch.Tensor, topk: int) -> Shape | None:
    """The shape of these experts (uint8 w13 [E, 2I, H/2], w2 [E, H, I/2]) if the kernel is built for it, else
    None (an unsupported tensor-parallel slice, another model, or a GPU without SM120's block-scaled MMA)."""
    from hibana.hardware.gb10 import sm120
    if not w13.is_cuda or not sm120(w13.device.index):
        return None
    for s in SHAPES.values():
        if (w13.dtype == w2.dtype == torch.uint8 and tuple(w13.shape) == (s.experts, 2 * s.inter, s.hidden // 2)
                and tuple(w2.shape) == (s.experts, s.hidden, s.inter // 2) and topk <= s.topk):
            return s
    return None


def moe(x: torch.Tensor, ids: torch.Tensor, w13, s13, w2, s2, g1, g2, a13, a2, max_experts: int) -> torch.Tensor:
    """x bf16 [M, H], ids int32 [M, k] -> bf16 [M * k, H], row r * k + j the output of pair (r, j); an entry of ids
    outside [0, E) leaves its output row unwritten. `max_experts`: the most distinct experts the call can name (a launch
    bound only: each launch strides over the call's distinct experts)."""
    return _module().moe(x, ids, w13, s13, w2, s2, g1, g2, a13.reshape(1), a2.reshape(1), max(1, max_experts))
