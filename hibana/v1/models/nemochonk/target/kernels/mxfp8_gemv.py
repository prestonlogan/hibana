"""MXFP8 products of up to MAX_ROWS rows (csrc/mxfp8_gemv.cu): dense, 6-bit, by input column, and each dense one with
the clamped squared ReLU after it."""

from __future__ import annotations

from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load

MAX_ROWS = 8


@cache
def module():
    return load("mxfp8_gemv")


def gemv(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return module().mxfp8_gemv(x.contiguous(), weight.view(torch.uint8), scale)


def gemv_relu2(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    return module().mxfp8_gemv_relu2(x.contiguous(), weight.view(torch.uint8), scale, float(clamp_scale))


def sparse_col(x: torch.Tensor, columns: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """`columns` [K, N] and `scale` [K / 32, N]: the matrix by input column, so columns whose input is zero are not read."""
    return module().mxfp8_sparse_col(x.contiguous(), columns, scale)


def gemv6(x: torch.Tensor, codes: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    return module().mxfp6_gemv(x.contiguous(), codes, exponents)


def gemv6_relu2(x: torch.Tensor, codes: torch.Tensor, exponents: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    return module().mxfp6_gemv_relu2(x.contiguous(), codes, exponents, float(clamp_scale))
