"""The v1 NemoChonk kernels against plain torch, on random weights."""

from __future__ import annotations

import pytest
import torch

from hibana.kernels.verify_conv import verify_convolve
from hibana.v1.models.nemochonk.target.kernels import dsa_topk, gdp_verify, mxfp4_moe, mxfp8_gemv, nemochonk_ops, nf11, q8g32_asym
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


@pytest.mark.parametrize("rows", [1, 6, 8, 16])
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


@pytest.mark.parametrize("rows", [1, 5, 9, 40])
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


def _fp32_step(state, k, v, decay, beta, a_log, bias):
    """One token of the recurrence, [heads, 64, 128] FP32."""
    state = state * torch.exp(-torch.exp(a_log) * torch.nn.functional.softplus(decay.float() + bias))[:, None, None]
    for u in range(3):
        key = k[:, u].float()
        key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        update = (v[:, u].float() - torch.einsum("hvk,hk->hv", state, key)) * torch.sigmoid(beta[:, u].float())[:, None]
        state = state + update[..., None] * key[:, None]
    return state


def test_a_commit_replays_the_accepted_rows():
    batch, steps, heads = 3, 4, 24
    q, k, v = (rand_bf16((batch * steps, heads, *tail), 1.0) for tail in ((128,), (3, 128), (3, 64)))
    decay, beta = rand_bf16((batch * steps, heads), 1.0), rand_bf16((batch * steps, heads, 3), 1.0)
    a_log, bias = torch.randn(heads, device="cuda"), torch.randn(heads, device="cuda")
    slots, counts = (torch.tensor(t, dtype=torch.int32, device="cuda") for t in ([4, 0, 2], [1, 4, 2]))
    start = torch.randn((batch, heads, 64, 128), device="cuda")
    pool = torch.zeros((2, 5, heads, 64, 128), dtype=torch.float16, device="cuda")
    gdp_verify.store(start, pool[1], slots, 1)
    rounded = pool[1][slots.long()]
    assert ((rounded.float() - start).abs() <= start.abs() * 2.0 ** -10 + 2.0 ** -24).all()
    assert abs(float(((rounded.float() - start) / start.abs()).mean())) < 2.0 ** -16  # up as often as down

    saved = torch.zeros((2, batch, steps + 1, gdp_verify.replay_width(heads)), dtype=torch.bfloat16, device="cuda")
    out = gdp_verify.recurrent(q, k, v, decay, beta, a_log, bias, pool[1], slots, 1, saved[1])
    assert torch.equal(pool[1][slots.long()], rounded)  # verifying leaves the state alone
    gates = torch.stack([a_log, bias]).expand(2, -1, -1).contiguous()
    gdp_verify.commit(saved, gates, pool, slots, counts)
    for i in range(batch):
        state = rounded[i].float()
        for j in range(int(counts[i])):
            at = i * steps + j
            state = _fp32_step(state, k[at], v[at], decay[at], beta[at], a_log, bias)
            query = q[at].float() / (q[at].float().square().sum(-1, keepdim=True) + 1e-6).sqrt() * 128 ** -0.5
            want = torch.einsum("hvk,hk->hv", state, query)
            assert (out[at].float() - want).norm() / want.norm() < 0.01
        assert (pool[1, slots[i]].float() - state).norm() / state.norm() < 1e-3

    one = rounded[:1].clone()  # decoding a row is verifying and keeping it
    row = gdp_verify.recurrent(*(t[:1] for t in (q, k, v, decay, beta)), a_log, bias, one, torch.zeros(1, dtype=torch.int32, device="cuda"), 1)
    assert torch.equal(row, out[:1]) and torch.equal(one[0], pool[1, slots[0]])


@pytest.mark.parametrize("batch, steps", [(1, 9), (4, 2)])
def test_the_verified_convolution_is_the_shared_one_and_its_windows_commit(batch, steps):
    dim = 512
    x, states, weight = rand_bf16((batch * steps, dim), 2.0), rand_bf16((6, dim, 3), 2.0), rand_bf16((dim, 4), 1.0)
    slots = torch.randperm(6, device="cuda")[:batch].to(torch.int32)
    got, want = (torch.zeros((batch, 9, dim, 3), dtype=torch.bfloat16, device="cuda") for _ in range(2))
    assert torch.equal(nemochonk_ops.verify_convolve(x, states, weight, slots, got), verify_convolve(x, states, weight, slots, want, steps))
    assert torch.equal(got, want)
    counts = torch.randint(1, steps + 1, (batch,), dtype=torch.int32, device="cuda")
    pool = states[None].clone()
    nemochonk_ops.gdp_commit_conv(pool, got[None], slots, counts)
    assert torch.equal(pool[0, slots.long()], got[torch.arange(batch), counts.long() - 1])


@pytest.mark.parametrize("rows", [4, 8, 12])
def test_the_router_and_down_projection_in_one_launch_are_the_separate_products(rows):
    w, bias, x = rand_bf16((512 + 768, 3072)), torch.randn(512, device="cuda"), rand_bf16((rows, 3072), 1.0)
    biased, scores, latent = nf11.route_down(x, nf11.pack(w), bias)
    want = torch.nn.functional.linear(x.float(), w.float())
    assert (latent.float() - want[:, 512:]).norm() / want[:, 512:].norm() < 0.005
    assert (scores - want[:, :512].sigmoid()).abs().max() < 1e-3 and torch.allclose(biased, scores + bias, atol=1e-5)


@pytest.mark.parametrize("rows", [2, 6, 8, 9, 16])
def test_the_5_bit_copy_matches_its_dequantized_product(rows):
    n, exact, k = 72, 24, 3072
    codes = torch.randint(0, 32, (n, k), device="cuda")
    ranges = torch.stack([torch.rand((n, k // 32), device="cuda") * 1e-3 + 1e-4, -torch.rand((n, k // 32), device="cuda") * 2e-2], -1).half()
    bits = ((codes.view(n, -1, 8).to(torch.int64) << (5 * torch.arange(8, device="cuda"))).sum(-1, keepdim=True) >> (8 * torch.arange(5, device="cuda"))) & 255
    tail, x = rand_bf16((exact, k)), rand_bf16((rows, k), 1.0)
    w = torch.cat([codes * ranges[..., 0].float().repeat_interleave(32, 1) + ranges[..., 1].float().repeat_interleave(32, 1), tail.float()])
    packed = q8g32_asym.Q8G32Asym(None, None, tail, (bits.view(n, -1).to(torch.uint8), ranges))
    want = x.float() @ w.t()
    assert (q8g32_asym.gemv(x, packed).float() - want).norm() / want.norm() < 0.005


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
