"""Fused 3-stream wide residual connections (csrc/wide_residual.cu) for NemoChonk.

Fuses wide-residual write(streams, update, extra_update, max_forget) + up to 2 reads + RMSNorm
(+ optional MXFP8 block-32 quantization) into a single DRAM pass over streams [T, 3 * D].
All cast points match the exact BF16/FP32 rounding boundaries of the PyTorch reference.
"""
from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "wide_residual.cu"


@functools.cache
def _module():
    return load_cuda_extension("hibana_wide_residual", _SRC)


def wide_write_read_norm(
    streams: torch.Tensor,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    *,
    eps1: float = 1e-5,
    update: torch.Tensor | None = None,
    extra_update: torch.Tensor | None = None,
    write_logit: torch.Tensor | None = None,
    retention_logit: torch.Tensor | None = None,
    max_forget: float = 0.1,
    store_normed1: bool = True,
    quantize1: bool | str = False,
    read_logit2: torch.Tensor | None = None,
    weight2: torch.Tensor | None = None,
    eps2: float = 1e-5,
    store_normed2: bool = True,
    quantize2: bool | str = False,
    swizzle_scales: bool = True,
    inplace_write: bool = False,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None],
    tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None] | None,
]:
    """Optional wide-residual write followed by 1 or 2 read + RMSNorm (+ optional MXFP8 quant) in one pass.

    Returns `(new_streams, (out1, (q1, s1) | None), (out2, (q2, s2) | None) | None)`.
    When `update is None`, `new_streams` is `streams` (no write performed).
    """
    t, width = streams.shape
    d = weight1.shape[0]
    dev = streams.device

    write = update is not None
    if write:
        new_streams = streams if inplace_write else torch.empty_like(streams, memory_format=torch.contiguous_format)
        wl = write_logit if write_logit.is_contiguous() else write_logit.contiguous()
        rl = retention_logit if retention_logit.is_contiguous() else retention_logit.contiguous()
        upd = update if update.dtype == torch.bfloat16 else update.to(torch.bfloat16)
        ext = (
            extra_update
            if (extra_update is None or extra_update.dtype == torch.bfloat16)
            else extra_update.to(torch.bfloat16)
        )
    else:
        new_streams = streams
        wl = rl = upd = ext = None

    def _alloc_read(store: bool, quant: bool | str):
        out = torch.empty((t, d), dtype=torch.bfloat16, device=dev) if store else None
        if quant == "w3":
            q = torch.empty((t, d), dtype=torch.float8_e4m3fn, device=dev)
            s = torch.empty((t, d // 32), dtype=torch.float32, device=dev)
        elif quant:
            q = torch.empty((t, d), dtype=torch.float8_e4m3fn, device=dev)
            if swizzle_scales:
                assert (d // 32) % 4 == 0, "swizzled scales need a group count divisible by 4"
                sf_rows = ((t + 127) // 128) * 128
                s = torch.empty((sf_rows * (d // 32),), dtype=torch.uint8, device=dev)
            else:
                s = torch.empty((t, d // 32), dtype=torch.uint8, device=dev)
        else:
            q = s = None
        return out, q, s

    out1, q1, s1 = _alloc_read(store_normed1, quantize1)
    read2 = read_logit2 is not None
    if read2:
        assert weight2 is not None
        out2, q2, s2 = _alloc_read(store_normed2, quantize2)
        rl2 = read_logit2 if read_logit2.is_contiguous() else read_logit2.contiguous()
    else:
        out2 = q2 = s2 = rl2 = None

    if t > 0:
        rl1 = read_logit1 if read_logit1.is_contiguous() else read_logit1.contiguous()
        _module().wide_residual_fused(
            streams,
            new_streams if write else None,
            upd,
            ext,
            wl,
            rl,
            float(max_forget),
            rl1,
            weight1,
            float(eps1),
            out1,
            q1,
            s1,
            rl2,
            weight2,
            float(eps2),
            out2,
            q2,
            s2,
            swizzle_scales,
        )

    res1 = (out1, (q1, s1) if quantize1 else None)
    res2 = (out2, (q2, s2) if quantize2 else None) if read2 else None
    return new_streams, res1, res2


def wide_read_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    quantize: bool = False,
    swizzle_scales: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Single fused read + RMSNorm (+ optional MXFP8 quant)."""
    _, (out, qpair), _ = wide_write_read_norm(
        streams,
        read_logit,
        weight,
        eps1=eps,
        store_normed1=True,
        quantize1=quantize,
        swizzle_scales=swizzle_scales,
    )
    return (out, qpair) if quantize else out


def rms_norm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Vectorized CUDA RMSNorm for BF16 tensors with `D % 8 == 0` and `stride(-1) == 1`."""
    shape = x.shape
    d = shape[-1]
    if x.numel() == 0:
        return torch.empty_like(x)
    if x.ndim == 2 and x.stride(-1) == 1:
        x_2d = x
    elif x.ndim == 1 and x.stride(-1) == 1:
        x_2d = x.unsqueeze(0)
    else:
        x_2d = x.reshape(-1, d)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    out = _module().rms_norm(x_2d, w, float(eps))
    return out if out.shape == shape else out.view(shape)
