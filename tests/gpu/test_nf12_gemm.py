# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the general NF12 decode/verify linear kernels (`hibana.kernels.nf12`, `csrc/nf12_gemm.cu`)."""

from __future__ import annotations

import pytest
import torch

from hibana.kernels import inkling, nf12

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DEVICE = torch.device("cuda")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    return float((af @ bf) / (af.norm() * bf.norm() + 1e-12))


def _make_weight(sizes: tuple[int, ...], k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn((sum(sizes), k), generator=gen) * 0.02
    if len(sizes) > 1:
        w[sizes[0]:] *= 8.0  # different magnitude per stacked segment -> distinct shift/scale
    # Force escaped outlier groups and zero padding rows
    idx = torch.randint(0, w.numel(), (min(2048, max(32, w.numel() // 512)),), generator=gen)
    w.view(-1)[idx] *= 2.0 ** 10
    w[-16:] = 0.0
    return w.to(torch.bfloat16).to(DEVICE)


@pytest.mark.parametrize("rows", [1, 2, 3, 4])
@pytest.mark.parametrize("sets", [1, 3])
def test_nf12_gemv_matches_bf16_bit_for_bit(rows: int, sets: int):
    k = 2304
    sizes = (1024, 512, 512)
    w = _make_weight(sizes, k, seed=100 + rows * 10 + sets)
    w12 = nf12.checked(w, sizes)
    gen = torch.Generator().manual_seed(200 + rows * 10 + sets)
    x = torch.randn((sets, rows, k), generator=gen).to(torch.bfloat16).to(DEVICE)
    inp = x if sets == 3 else x[0]

    ref = inkling.gemv(inp, w, sizes[0], sizes[0] + sizes[1])
    got = nf12.gemv(inp, w12)
    got_lin = nf12.nf12_linear(inp, w12)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(got_lin.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("rows,sets", [(5, 1), (8, 3), (16, 1), (17, 3), (24, 3)])
def test_nf12_qkv_matches_bf16_bit_for_bit(rows: int, sets: int):
    k = 2304
    sizes = (1056, 512, 512)
    w = _make_weight(sizes, k, seed=300 + rows * 10 + sets)
    w12 = nf12.checked(w, sizes)
    gen = torch.Generator().manual_seed(400 + rows * 10 + sets)
    x = torch.randn((sets, rows, k), generator=gen).to(torch.bfloat16).to(DEVICE)
    inp = x if sets == 3 else x[0]

    ref = inkling.qkv(inp, w, sizes[0], sizes[0] + sizes[1])
    got = nf12.qkv(inp, w12)
    got_lin = nf12.nf12_linear(inp, w12)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(got_lin.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("rows", [25, 32, 33, 40, 48])
@pytest.mark.parametrize("sets", [1, 3])
def test_nf12_qkv_wide_rows_25_to_48(rows: int, sets: int):
    """NT = 4..6 (M = 25..48): shared-memory union path stays exact vs FP64 and batch-invariant."""
    k = 4096
    sizes = (1536, 512, 528) if sets == 3 else (2064,)  # includes a non-multiple-of-32 partial tile
    w = _make_weight(sizes, k, seed=500 + rows * 10 + sets)
    w12 = nf12.checked(w, sizes)
    gen = torch.Generator().manual_seed(600 + rows * 10 + sets)
    x = torch.randn((sets, rows, k), generator=gen).to(torch.bfloat16).to(DEVICE)
    inp = x if sets == 3 else x[0]

    got = nf12.nf12_linear(inp, w12)
    want = torch.cat([x[min(i, sets - 1)].double() @ part.double().T for i, part in enumerate(w.split(sizes))], dim=1)
    assert ((got.double() - want).abs().max() / want.abs().max()).item() < 0.01
    assert _cosine(got, want) > 0.99999

    # Row-0 bits must not depend on how many rows share the launch
    narrow = nf12.qkv(inp[:, :8].contiguous() if sets == 3 else inp[:8].contiguous(), w12)
    assert torch.equal(got[:8].view(torch.int16), narrow.view(torch.int16))


@pytest.mark.parametrize("rows", [8, 24, 32, 48])
def test_nf12_qkv_split_k(rows: int):
    n, k = 512, 4096  # 16 tiles < SM count -> splits > 1
    splits = nf12.qkv_splits(n, k, DEVICE)
    assert splits > 1
    w = _make_weight((n,), k, seed=700 + rows)
    w12 = nf12.checked(w)
    gen = torch.Generator().manual_seed(800 + rows)
    x = torch.randn((rows, k), generator=gen).to(torch.bfloat16).to(DEVICE)

    got = nf12.nf12_linear(x, w12, splits=splits)
    want = x.double() @ w.double().T
    assert ((got.double() - want).abs().max() / want.abs().max()).item() < 0.01
    assert _cosine(got, want) > 0.99999
    if rows <= inkling.QKV_ROWS:
        ref = inkling.qkv(x, w, splits=splits)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("rows,use_split", [(1, False), (4, False), (16, False), (32, False), (48, False), (32, True), (48, True)])
def test_nf12_cuda_graph_capture_and_replay(rows: int, use_split: bool):
    n, k = (512, 4096) if use_split else (2048, 4096)
    splits = nf12.qkv_splits(n, k, DEVICE) if use_split else 1
    w = _make_weight((n,), k, seed=900 + rows + int(use_split))
    w12 = nf12.checked(w)

    x_buf = torch.randn((rows, k), dtype=torch.bfloat16, device=DEVICE)
    # Eager warmup allocates split-K workspace before graph capture
    _ = nf12.nf12_linear(x_buf, w12, splits=splits)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_buf = nf12.nf12_linear(x_buf, w12, splits=splits)

    x_fresh = torch.randn((rows, k), dtype=torch.bfloat16, device=DEVICE)
    x_buf.copy_(x_fresh)
    g.replay()
    torch.cuda.synchronize()
    ref = nf12.nf12_linear(x_fresh, w12, splits=splits)
    assert torch.equal(y_buf.view(torch.int16), ref.view(torch.int16))


def test_nf12_validation_errors():
    w = _make_weight((256,), 512, seed=999)
    w12 = nf12.checked(w)
    with pytest.raises(RuntimeError):
        nf12.gemv(torch.randn((5, 512), dtype=torch.bfloat16, device=DEVICE), w12)
    with pytest.raises(RuntimeError):
        nf12.qkv(torch.randn((nf12.QKV_ROWS + 1, 512), dtype=torch.bfloat16, device=DEVICE), w12)
    with pytest.raises(RuntimeError):
        nf12.qkv(torch.randn((8, 512), dtype=torch.bfloat16, device=DEVICE), w12, splits=3)
