"""Native vectorized CUDA elementwise/residual kernels for NemoChonk-Nano."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "nemochonk_ops.cu"


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_nemochonk_ops_{rev}", sources=[str(_SRC)],
                extra_cuda_cflags=["-O3"], verbose=False)


def wide_write_read_rms(*args):
    return module().wide_write_read_rms(*args)


def gated_rms_norm_64(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return module().gated_rms_norm_64(x, z, w, float(eps))


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    return module().clamped_relu2(x, float(scale))


def bf16_gather_dot(x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return module().bf16_gather_dot(x.contiguous(), w, ids.contiguous())


def minp_candidates(logits: torch.Tensor, row_delta: torch.Tensor):
    return module().minp_candidates(logits.contiguous(), row_delta.contiguous())


def minp_verify(logits, row_delta, tokens, q, support, u_rand, temps):
    return module().minp_verify(logits.contiguous(), row_delta.contiguous(), tokens.contiguous(), q.contiguous() if q is not None else None, support.contiguous() if support is not None else None, u_rand.contiguous(), temps.contiguous())


def minp_verify_compact(cand_vals, cand_ids, row_delta, tokens, q, support, u_rand, temps):
    return module().minp_verify_compact(
        cand_vals.contiguous(), cand_ids.contiguous(), row_delta.contiguous(), tokens.contiguous(),
        q.contiguous() if q is not None else None, support.contiguous() if support is not None else None,
        u_rand.contiguous(), temps.contiguous(),
    )


def mqa_decode_sk8(q, k_cache, v_cache, kv_pages, kv_lens, part_o, part_m, part_l, scale: float):
    return module().mqa_decode_sk8(q, k_cache, v_cache, kv_pages, kv_lens, part_o, part_m, part_l, float(scale))


def gdp_commit_states(ssm_dst, ssm_src, conv_dst, conv_src, meta, any_ssm: bool):
    return module().gdp_commit_states(ssm_dst, ssm_src, conv_dst, conv_src, meta, bool(any_ssm))
