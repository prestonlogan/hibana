"""The v1 NemoChonk kernels against plain torch, on random weights."""

from __future__ import annotations

import pytest
import torch

from hibana.v1.models.nemochonk.target.kernels import dsa_topk, gdp_verify, mxfp4_moe, mxfp8_gemv, nf11, q8g32_asym
from tests.gpu._nemochonk_helpers import dequant_mxfp4, pack_mxfp4, rand_bf16, ref_clamped_relu2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _columns(k: int, rows: int):
    """One-hot inputs, `rows` at a time: a product with them reads the matrix back column by column."""
    eye = torch.eye(k, dtype=torch.bfloat16, device="cuda")[::37]
    return [(range(0, k, 37)[a:a + rows], eye[a:a + rows]) for a in range(0, eye.shape[0], rows)]


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
def test_the_11_bit_copy_is_lossless(rows):
    w = rand_bf16((64, 1024))
    w[::7, ::5] *= 2.0 ** 20  # exponents outside the 3-bit window: escapes
    w[::11, ::3] = 0
    packed = nf11.pack(w)
    assert packed.escapes.numel()
    for at, x in _columns(1024, rows):
        assert torch.equal(nf11.gemv(x, packed), w[:, list(at)].t())


@pytest.mark.parametrize("rows", [1, 8, 16])
def test_the_8_bit_copy_stays_within_half_a_step_and_keeps_its_exact_rows(rows):
    w = rand_bf16((96, 1024))
    packed = q8g32_asym.pack(w, exact_rows=32)
    step = packed.ranges[..., 0].float()
    for at, x in _columns(1024, rows):
        got, want = q8g32_asym.gemv(x, packed), w[:, list(at)].t()
        assert torch.equal(got[:, 64:], want[:, 64:])
        error = (got[:, :64].float() - want[:, :64].float()).abs()
        assert (error <= 0.51 * step[:, [i // 32 for i in at]].t() + want[:, :64].float().abs() * 2.0 ** -7).all()


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_reading_by_column_matches_reading_by_row(rows):
    codes = torch.randint(0, 0x70, (128, 1024), dtype=torch.uint8, device="cuda") | (torch.randint(0, 2, (128, 1024), dtype=torch.uint8, device="cuda") << 7)
    scale = torch.randint(110, 120, (128, 32), dtype=torch.uint8, device="cuda")
    x = rand_bf16((rows, 1024), 1.0).clamp_min(0)
    dense = mxfp8_gemv.gemv(x, codes, scale).float()
    sparse = mxfp8_gemv.sparse_col(x, codes.t().contiguous(), scale.t().contiguous()).float()
    assert torch.allclose(sparse, dense, rtol=0.02, atol=1e-3 * dense.abs().max().item())


@pytest.mark.parametrize("rows", [1, 5, 40])
def test_the_experts_match_dequantized_products(rows):
    n, up, down = 16, 4096, 768
    w1, w2 = rand_bf16((n, up, down)), rand_bf16((n, down, up))
    (p1, s1), (p2, s2) = pack_mxfp4(w1), pack_mxfp4(w2)
    x = rand_bf16((rows, down), 1.0)
    ids = torch.stack([torch.randperm(n, device="cuda")[:10] for _ in range(rows)]).to(torch.int32)
    weights = torch.rand((rows, 10), device="cuda")
    got = mxfp4_moe.experts(x, ids, weights, p1, s1, *mxfp4_moe.by_column(p2, s2), 16.0).float()
    d1, d2 = dequant_mxfp4(p1, s1), dequant_mxfp4(p2, s2)
    hidden = ref_clamped_relu2(torch.einsum("rd,rkud->rku", x.float(), d1[ids.long()]).to(torch.bfloat16), 16.0)
    want = torch.einsum("rku,rkdu,rk->rd", hidden.float(), d2[ids.long()], weights)
    assert (got - want).norm() / want.norm() < 0.01


def test_a_verified_block_leaves_the_states_single_steps_leave():
    rows, heads = 4, 24
    q, k, v = rand_bf16((rows, heads, 128), 1.0), rand_bf16((rows, heads, 3, 128), 1.0), rand_bf16((rows, heads, 3, 64), 1.0)
    decay, beta = rand_bf16((rows, heads), 1.0), rand_bf16((rows, heads, 3), 1.0)
    a_log, bias = torch.randn(heads, device="cuda"), torch.randn(heads, device="cuda")
    start = torch.randn((1, heads, 64, 128), device="cuda")
    slot = torch.zeros(1, dtype=torch.int32, device="cuda")

    stepped, outs, states = start.clone(), [], []
    for i in range(rows):
        outs.append(gdp_verify.recurrent(*(t[i:i + 1] for t in (q, k, v, decay, beta)), a_log, bias, stepped, slot))
        states.append(stepped.clone())
    pool, inner = start.clone(), torch.zeros((1, rows, heads, 64, 128), device="cuda")
    out = gdp_verify.recurrent(q, k, v, decay, beta, a_log, bias, pool, slot, cu_seqlens=torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
                               inter_ssm=inner, inter_indices=slot, inplace_state=False)
    assert torch.equal(out, torch.cat(outs))
    assert torch.equal(pool, states[-1])  # the last row's state is the slot's own: the round copies back only shorter blocks
    assert torch.equal(inner[0, :rows - 1], torch.cat(states[:-1]))


@pytest.mark.parametrize("n, topk", [(2056, 2048), (20000, 2048)])
def test_the_page_selection_is_the_earliest_top_k_in_order(n, topk):
    scores = (torch.randn((3, n), device="cuda") * 4).round().to(torch.float16) / 4  # many ties
    last = torch.tensor([n - 1, n - 3, topk + 1], dtype=torch.int32, device="cuda")
    scores.masked_fill_(torch.arange(n, device="cuda") > last[:, None], float("-inf"))
    pages = torch.randperm(n, device="cuda").to(torch.int32)
    out = torch.full((3, topk), -1, dtype=torch.int32, device="cuda")
    dsa_topk.module().dsa_topk(scores, last, pages, out)
    at = scores.float().sort(dim=-1, descending=True, stable=True).indices[:, :topk].sort(-1).values
    assert torch.equal(out, pages[at])
