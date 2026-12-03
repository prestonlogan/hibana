"""Python loader for Hybrid SM121 Fused HyperConnection.mix (M<=4 streaming v2, M=5..16 pre-packed BF16 TC v4)."""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent / "csrc"
_SRC_V2 = _DIR / "hyper_mix_cuda.cu"
_SRC_TC = _DIR / "hyper_mix_tc.cu"
_PREPACK_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_PARTS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


@lru_cache(maxsize=1)
def _mod_v2():
    from hibana.kernels.jit import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC_V2.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_hyper_mix_v2_{rev}", sources=[str(_SRC_V2)], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


@lru_cache(maxsize=1)
def _mod_tc():
    from hibana.kernels.jit import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC_TC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_hyper_mix_tc_{rev}", sources=[str(_SRC_TC)], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


def prepack_weights(w_down: torch.Tensor, w_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    key = (w_down.data_ptr(), w_up.data_ptr())
    packed = _PREPACK_CACHE.get(key)
    if packed is None:
        mod = _mod_tc()
        packed = (mod.prepack_fp8(w_down.contiguous()), mod.prepack_fp8(w_up.contiguous()))
        _PREPACK_CACHE[key] = packed
    return packed


def hyper_mix_fp8_cuda(
    normed: torch.Tensor,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    hidden: int,
) -> torch.Tensor:
    m = normed.shape[0]
    n_c = normed.contiguous()
    sd = s_down.reshape(1).contiguous()
    su = s_up.reshape(1).contiguous()
    if m <= 4:
        return _mod_v2().hyper_mix_fp8(n_c, w_down, sd, w_up, su, int(hidden))
    mod = _mod_tc()
    key = (w_down.data_ptr(), w_up.data_ptr())
    packed = _PREPACK_CACHE.get(key)
    if packed is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("hyper_mix_fp8_cuda: weights not prepacked before CUDA graph capture")
        packed = (mod.prepack_fp8(w_down.contiguous()), mod.prepack_fp8(w_up.contiguous()))
        _PREPACK_CACHE[key] = packed
    stream_key = (normed.device.index or 0, 0)
    parts = _PARTS_CACHE.get(stream_key)
    if parts is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("hyper_mix_fp8_cuda: parts buffer not preallocated before CUDA graph capture")
        parts = torch.empty((8, 16, int(w_down.shape[0])), dtype=torch.float32, device=normed.device)
        _PARTS_CACHE[stream_key] = parts
    return mod.hyper_mix_tc_prepack(n_c, packed[0], sd, packed[1], su, parts, int(w_down.shape[0]), int(hidden))
