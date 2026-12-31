"""GPU tests for NemoChonkMtpHead, ShortlistHead, MoE route_budget, GDP device_accept, FP32 relax/sampled verify, and DraftGraphs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from hibana.cache.spec_budget import SpecConfig, budget as compute_budget, verify_bytes
from hibana.cache.state_pool import StatePool
from hibana.engine import config
from hibana.engine.accept import accept_block
from hibana.engine.context import ForwardContext
from hibana.engine.contracts import FeatureRequest
from hibana.kernels.dsa_indexer import WEIGHTS_SCALE
from hibana.kernels.gdp import AcceptedState, gdp_commit
from hibana.kernels.mxfp8 import Mxfp8Linear, clamped_relu2
from hibana.kernels.relaxed_rank import SKIPPED, rank_gap
from hibana.kernels.sampled_verify import verify_candidates
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.nemochonk.config import ACTIVATION_TANH_CLAMP_SCALE
from hibana.model.nemochonk.moe import NemoChonkShortcutMoe
from hibana.model.nemochonk.mtp import NemoChonkMtpHead
from hibana.proposers.draft_head import ShortlistHead
from hibana.proposers.mtp import MtpProposer
from hibana.proposers.mtp_graphs import DraftGraphs
from hibana.target import NEMOCHONK, Target
from tests.gpu._nemochonk_helpers import (
    dequant_mxfp4, make_mtp_weights, make_small_target, nemochonk_snapshot_or_skip, ref_rms_norm,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _make_fake_model(target, *, seed: int = 123, device: str = "cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    embed = (torch.randn((target.vocab_size, target.hidden_size), generator=g) * 0.05).to(device=device, dtype=torch.bfloat16)
    out_w = (torch.randn((target.vocab_size, target.hidden_size), generator=g) * 0.05).to(device=device, dtype=torch.bfloat16)
    return SimpleNamespace(target=target, tok_embeddings=embed, output_weight=out_w,
                           head_logits=lambda normed: torch.mm(normed.to(out_w.dtype), out_w.t(), out_dtype=torch.float32))


def _ref_mtp_sequence(head: NemoChonkMtpHead, model, tokens: torch.Tensor, hiddens: torch.Tensor, target):
    L, dev, eps = tokens.shape[0], tokens.device, target.rms_norm_eps
    e = ref_rms_norm(F.embedding(tokens, model.tok_embeddings), head.norm_e_weight, eps).float()
    h = ref_rms_norm(hiddens, head.norm_h_weight, eps).float()
    u = F.linear(torch.cat([e, h], dim=-1), head.mtp_linear.dequantize().float())
    na = ref_rms_norm(u, head.attention_norm, eps).float()
    q = F.linear(na, head.wq.dequantize().float()).view(L, target.num_attention_heads, target.head_dim)
    k = F.linear(na, head.wk.dequantize().float()).view(L, target.num_kv_heads, target.head_dim).squeeze(1)
    v = F.linear(na, head.wv.dequantize().float()).view(L, target.num_kv_heads, target.head_dim).squeeze(1)
    idx = head.indexer
    kw = F.linear(na, idx.wk_weights_proj.float())
    kl = F.layer_norm(kw[:, :idx.head_dim], (idx.head_dim,), idx.k_norm_weight.float(), idx.k_norm_bias.float(), eps=idx.eps)
    def _q8(xf):
        sc = torch.exp2(torch.ceil(torch.log2(xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / 448.0)))
        return (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc
    k_idx = _q8(kl)
    q_idx = _q8(F.linear(F.layer_norm(na, (target.hidden_size,), idx.q_input_norm_weight.float(), idx.q_input_norm_bias.float(), eps=idx.eps), idx.wq_b.dequantize().float()).view(L, idx.n_heads, idx.head_dim))
    w_idx = kw[:, idx.head_dim:]
    ao = torch.empty((L, target.num_attention_heads, target.head_dim), dtype=torch.float32, device=dev)
    for t in range(L):
        sel = torch.arange(t + 1, device=dev) if t + 1 <= head.index_topk else (torch.relu(torch.einsum("hd,shd->hs", q_idx[t], k_idx[:t+1].unsqueeze(1).expand(-1, idx.n_heads, -1))) * w_idx[t].unsqueeze(-1) * WEIGHTS_SCALE).sum(0).topk(head.index_topk).indices
        ao[t] = torch.softmax((q[t] @ k[sel].t()) * head.sm_scale, dim=-1) @ v[sel]
    rmid = u + F.linear(ao.reshape(L, -1), head.wo.dequantize().float())
    nffn, rin = ref_rms_norm(rmid, head.ffn_norm, eps).float(), ref_rms_norm(u, head.moe.shortcut_moe_pre_norm, eps).float()
    scores = torch.sigmoid(F.linear(rin, head.moe.gate_weight.float()))
    tids = (scores + head.moe.router_biases.float()).topk(head.moe.topk, dim=-1).indices
    sel_s = scores.gather(1, tids)
    wts = (sel_s / (sel_s.sum(dim=-1, keepdim=True) + 1e-20)) * head.moe.routed_scale
    dw = (head.moe.routed_expert_down_proj if head.moe.routed_expert_down_proj is not None else head.moe.routed_down_fp8.dequantize()).float()
    uw = (head.moe.routed_expert_up_proj if head.moe.routed_expert_up_proj is not None else head.moe.routed_up_fp8.dequantize()).float()
    lat = F.linear(rin, dw)
    def _unswiz(s):
        return s.view(s.shape[0], s.shape[1] // 128, s.shape[2] // 4, 32, 4, 4).permute(0, 1, 4, 3, 2, 5).reshape_as(s)
    w1d = dequant_mxfp4(head.moe.w1, _unswiz(head.moe.s1) if getattr(head.moe, "scales_swizzled", False) else head.moe.s1).float()
    w2d = dequant_mxfp4(head.moe.w2, _unswiz(head.moe.s2) if getattr(head.moe, "scales_swizzled", False) else head.moe.s2).float()
    macc = torch.zeros_like(lat)
    for t in range(L):
        for r in range(head.moe.topk):
            eid = int(tids[t, r].item())
            macc[t] += wts[t, r] * torch.matmul(clamped_relu2(torch.matmul(lat[t], w1d[eid].t()), clamp_scale=ACTIVATION_TANH_CLAMP_SCALE).float(), w2d[eid].t())
    ro = F.linear(ref_rms_norm(macc, head.moe.routed_expert_norm, eps).float(), uw)
    sh = F.linear(clamped_relu2(F.linear(nffn, head.moe.shared_experts.w1.dequantize().float()), clamp_scale=ACTIVATION_TANH_CLAMP_SCALE).float(), head.moe.shared_experts.w2.dequantize().float())
    d_all = ref_rms_norm(rmid + ro + sh, head.mtp_norm_weight, eps).float()
    return d_all, F.linear(d_all, model.output_weight.float())


@pytest.mark.parametrize("prefix_len", [12, 2064])
def test_nemochonk_mtp_head_matches_vllm_reference(prefix_len: int):
    target = make_small_target(pattern="M-*E", max_context=2200)
    w = make_mtp_weights(target, seed=101 + prefix_len)
    model = _make_fake_model(target, seed=7)
    num_pages = prefix_len + 32
    head = NemoChonkMtpHead(w, torch.device("cuda"), model, num_pages=num_pages, padding_rows=4)
    assert head.moe.scales_swizzled is True
    assert head.kv.k[0].dtype == torch.bfloat16 and head.kv.page_aux["idx.0"].shape == (num_pages + 4, 132)

    total = prefix_len + 3
    g = torch.Generator(device="cpu").manual_seed(55)
    tokens = torch.randint(0, target.vocab_size, (total,), generator=g, dtype=torch.int64).cuda()
    hiddens = (torch.randn((total, target.hidden_size), generator=g) * 0.5).to(device="cuda", dtype=torch.bfloat16)
    ref_d, ref_l = _ref_mtp_sequence(head, model, tokens, hiddens, target)

    pages, positions = torch.arange(1, total + 1, dtype=torch.int32, device="cuda"), torch.arange(total, dtype=torch.int64, device="cuda")
    head.write_kv(tokens[:prefix_len], hiddens[:prefix_len], positions[:prefix_len], pages[:prefix_len])
    d0 = head.forward(tokens[prefix_len:prefix_len+1], hiddens[prefix_len:prefix_len+1], positions[prefix_len:prefix_len+1], pages[prefix_len:prefix_len+1], [1], [pages[:prefix_len+1]])
    l0 = head.logits(d0)
    assert l0.dtype == torch.float32 and _cos(d0[0], ref_d[prefix_len]) > 0.99 and _cos(l0[0], ref_l[prefix_len]) > 0.99
    cur = d0
    for j in (1, 2):
        idx = prefix_len + j
        cur = head.forward(tokens[idx:idx+1], cur, positions[idx:idx+1], pages[idx:idx+1], [1], [pages[:idx+1]])
    assert torch.isfinite(cur).all()


@pytest.mark.parametrize("head_kind", ["bf16", "fp8", "mxfp8"])
@pytest.mark.parametrize("fmt,rescore", [("w3", 8), ("w2", 16)])
def test_shortlist_head_rescore(head_kind: str, fmt: str, rescore: int):
    torch.manual_seed(11)
    n, k = 4096, 512
    w_bf16 = (torch.randn(n, k, device="cuda") / (k ** 0.5) * 4.0).to(torch.bfloat16)
    lm_head = TrunkLinear(w_bf16, None) if head_kind == "bf16" else (TrunkLinear.from_bf16(w_bf16, "fp8") if head_kind == "fp8" else Mxfp8Linear.from_bf16(w_bf16))
    w_deq = w_bf16.float() if head_kind == "bf16" else ((lm_head.weight.float() * lm_head.scale.float()) if head_kind == "fp8" else lm_head.dequantize())

    x = torch.randn(32, k, device="cuda", dtype=torch.bfloat16)
    exact_logits = x.float() @ w_deq.t()
    head = ShortlistHead(lm_head, fmt=fmt, rescore=rescore)
    assert head.bytes == head.w3.bytes > 0 and (head.argmax(x) == exact_logits.argmax(-1)).float().mean().item() >= (0.94 if fmt == "w3" else 0.88)
    cand_ids, cand_vals = head.candidates(x, 4)
    assert cand_ids.shape == (32, 4) and cand_vals.dtype == torch.float32
    torch.testing.assert_close(cand_vals, exact_logits.gather(1, cand_ids), rtol=1e-4, atol=1e-4)


def test_shortcut_moe_route_budget_bitwise_and_bounded():
    target = make_small_target(num_experts=64, experts_per_token=10, moe_intermediate_size=128, moe_latent_size=128)
    w = make_mtp_weights(target, seed=77)
    head = NemoChonkMtpHead(w, torch.device("cuda"), _make_fake_model(target), num_pages=32)
    moe_off = head.moe
    assert moe_off.keep == 0 and moe_off.budget == 0 and moe_off.scales_swizzled is True

    def clone_cfg(cfg):
        with config.using(cfg):
            m = NemoChonkShortcutMoe(target.hidden_size, target.num_experts, target.experts_per_token, target.moe_intermediate_size, target.moe_latent_size,
                                      routed_scale=target.routed_scaling_factor, clamp_scale=ACTIVATION_TANH_CLAMP_SCALE, eps=target.rms_norm_eps).to("cuda")
        for attr in ("gate_weight", "router_biases", "routed_expert_norm", "routed_expert_down_proj", "routed_expert_up_proj"):
            if getattr(moe_off, attr) is not None:
                getattr(m, attr).data.copy_(getattr(moe_off, attr))
        m.w1, m.s1, m.w2, m.s2, m.scales_swizzled = moe_off.w1, moe_off.s1, moe_off.w2, moe_off.s2, moe_off.scales_swizzled
        return m

    torch.manual_seed(9)
    x = torch.randn(8, target.hidden_size, device="cuda", dtype=torch.bfloat16)
    ctx_dec = ForwardContext(mode="decode", kv_pool=None, state_pool=None, positions=None, slots=torch.tensor([1, 2, 3, 4, 5, 6, 0, 0], dtype=torch.int32, device="cuda"))
    moe_all10 = clone_cfg(config.current().replace(moe_keep=10, moe_budget=32))
    assert moe_all10.keep == 0 and torch.equal(moe_off.forward_routed(x, ctx=ctx_dec), moe_all10.forward_routed(x, ctx=ctx_dec))
    out_cap = clone_cfg(config.current().replace(moe_keep=2, moe_budget=16)).forward_routed(x, ctx=ctx_dec)
    assert torch.equal(out_cap[6:], torch.zeros_like(out_cap[6:])) and out_cap[:6].abs().sum() > 0


def test_gdp_device_accept_bitwise_and_spec_budget():
    target = make_small_target()
    batch, steps = 3, 4
    expected_bytes = verify_bytes(batch, steps, "reconstruct", target)
    pool = StatePool(8, "cuda", target=target)
    rng = torch.Generator(device="cuda").manual_seed(21)
    pool.ssm_all.normal_(generator=rng)
    ref_pool = pool.ssm_all.clone()
    state = AcceptedState(pool, batch, steps, target.linear_num_key_heads, target.linear_num_householder)
    assert state.bytes + len(target.gdn_layer_ids) * batch * steps * target.conv_dim * target.conv_state_len * 2 == expected_bytes
    state.raw_k.normal_(generator=rng)
    state.raw_v.normal_(generator=rng)
    state.gates.uniform_(-2.0, -0.05, generator=rng)
    state.betas.uniform_(0.0, 1.8, generator=rng)
    slots, counts = torch.tensor([1, 2, 0], dtype=torch.int32, device="cuda"), torch.tensor([3, 1, 0], dtype=torch.int32, device="cuda")
    state.run(pool, slots, counts)
    gdp_commit(ref_pool, state.raw_k, state.raw_v, state.gates, state.betas, slots, counts)
    assert torch.equal(pool.ssm_all, ref_pool)

    with patch.object(Target, "snapshot_dir", return_value=Path("/tmp")), patch("hibana.cache.spec_budget.tensor_bytes", return_value=(1 << 30, 1 << 28)):
        fixed, page_bytes = compute_budget(SpecConfig("mtp", 3, "reconstruct"), batch, target=target)
    assert page_bytes == 2 * target.num_kv_heads * target.head_dim * 2 + 132 and fixed > verify_bytes(batch, 4, "reconstruct", target)


def test_spec_budget_real_95b_snapshot():
    nemochonk_snapshot_or_skip()
    fixed, page_bytes = compute_budget(SpecConfig("mtp", 3, "reconstruct"), 4, target=NEMOCHONK)
    assert page_bytes == 2 * NEMOCHONK.num_kv_heads * NEMOCHONK.head_dim * 2 + 132 and fixed > 0


@torch.inference_mode()
def test_fp32_relaxed_rank_accept_soft_and_mtp_sample():
    torch.manual_seed(31)
    b, k, v = 2, 3, 512
    logits_fp32 = torch.randn((b * (k + 1), v), device="cuda", dtype=torch.float32) * 2.0
    lv = logits_fp32.view(b, k + 1, v)
    z = lv.argmax(-1)
    row00_top2 = lv[0, 0].topk(2).indices[1].item()
    lv[0, 0, row00_top2] = lv[0, 0].max() - 0.25
    y = z[:, :k].clone()
    y[0, 0] = row00_top2
    above, gap = rank_gap(logits_fp32, torch.tensor([0, 1, -1], device="cuda"), torch.tensor([row00_top2, int(y[0, 1]), 0], device="cuda"))
    assert int(above[0]) == 1 and abs(float(gap[0]) - 0.25) < 1e-4 and int(above[2]) == SKIPPED and torch.isinf(gap[2])

    accepted, counts, flags = accept_block(y, z, lv[:, :k], torch.tensor([[3.0, 1.0], [0.5, 0.0]], device="cuda"),
                                           torch.tensor([4, 4], device="cuda"), torch.full((b, 8), -1, dtype=torch.int64, device="cuda"))
    assert accepted[0] == 3 and counts[0] == 4 and bool(flags[0, 0]) is True and bool(flags[0, 1]) is False

    top_vals, top_idx = lv.topk(64, dim=-1)
    rp = torch.zeros((b, 8), dtype=torch.float32, device="cuda")
    rp[:, :3] = torch.tensor([1.0, 20.0, 0.95], device="cuda")
    rp[0, 3:7] = torch.tensor([1.0, 4.0, float(torch.exp(torch.tensor(-0.5))), 1.0], device="cuda")
    acc_s, corr_s, flags_s, fit_s = verify_candidates(top_vals, top_idx, y, rp, torch.tensor([[1234, 0], [5678, 0]], dtype=torch.int64, device="cuda"))
    assert fit_s.all() and acc_s.shape == (b,) and corr_s.shape == (b,) and flags_s.shape == (b, k)

    target = make_small_target()
    head = NemoChonkMtpHead(make_mtp_weights(target, seed=88), torch.device("cuda"), _make_fake_model(target), num_pages=64, padding_rows=4)
    head.set_draft_head(None, fmt="w2", rescore=16)
    with config.using(config.current().replace(mtp_sample=True)):
        proposer = MtpProposer(head, SimpleNamespace(device=torch.device("cuda"), max_batch=2, max_context=64, kv_pool=SimpleNamespace(free_count=64)), k=3)
    req = SimpleNamespace(proposer_state=None, context_len=6, pages=torch.arange(0, 10, dtype=torch.int32, device="cuda"), output_ids=[1, 2, 3, 4, 5],
                          params=SimpleNamespace(greedy=False, temperature=1.0, top_k=16, top_p=0.95, min_p=0.0), rng_seed=99, sample_step=0, spec_rounds=0, private={})
    proposer.ingest_prefill(req, [1, 2, 3, 4, 5], 0, {"norm": torch.randn((5, target.hidden_size), device="cuda", dtype=torch.bfloat16)})
    proposer.start(req, 5)
    prop = proposer.propose([req], torch.tensor([[10, 11, 12]], dtype=torch.int32, device="cuda"),
                            SimpleNamespace(tokens=torch.tensor([5], device="cuda"), positions=torch.tensor([5], device="cuda")), graphs=False)
    assert prop.tokens.shape == (1, 3) and torch.allclose(prop.probabilities.sum(-1), torch.ones((1, 3), device="cuda"), atol=1e-4)

def test_draft_graphs_dense_selecting_switch_packed_and_feedback_isolation():
    target = make_small_target(max_context=2300)
    head = NemoChonkMtpHead(make_mtp_weights(target, seed=141), torch.device("cuda"), _make_fake_model(target, seed=142), num_pages=2300, padding_rows=32)
    assert head.moe.scales_swizzled is True
    proposer = MtpProposer(head, SimpleNamespace(device=torch.device("cuda"), max_batch=8, max_context=2280, kv_pool=SimpleNamespace(free_count=2300)), k=3)
    graphs = DraftGraphs(proposer)
    assert graphs.sparse_mqa is True and graphs._ws is None and graphs.variants == ("dense", "selecting")
    graphs.capture()
    g, n_pre, pages_pre = torch.Generator(device="cpu").manual_seed(143), 2100, torch.arange(1, 2101, dtype=torch.int32, device="cuda")
    head.write_kv(torch.randint(0, target.vocab_size, (n_pre,), generator=g).cuda(),
                  (torch.randn((n_pre, target.hidden_size), generator=g) * 0.4).to(device="cuda", dtype=torch.bfloat16), torch.arange(n_pre, device="cuda"), pages_pre)
    untouched_k, untouched_idx = head.kv.k[0][2150].clone(), head.kv.page_aux["idx.0"][2150].clone()
    for label, kv_len in (("dense", 16), ("selecting", 2100)):
        step_tok, step_hid = torch.tensor([17, 23, 31], dtype=torch.int64, device="cuda"), (torch.randn((3, target.hidden_size), generator=g) * 0.4).to(device="cuda", dtype=torch.bfloat16)
        wp = torch.tensor([2110, 2111, 2112] if label == "dense" else [2120, 2121, 2122], dtype=torch.int32, device="cuda")
        kv_list = [torch.cat([pages_pre[:kv_len], wp[i:i+1]]) for i in range(3)]
        d_eager = head.forward(step_tok, step_hid, torch.full((3,), kv_len, device="cuda"), wp, [1, 1, 1], kv_list)
        d_graph, tok_graph, _ = graphs.run(step_tok, step_hid, torch.full((3,), kv_len, device="cuda"), wp, kv_list, step=0)
        assert _cos(d_graph, d_eager) > 0.9999 and torch.equal(tok_graph, head.draft_head.argmax(head.head_input(d_eager)))
    s8_tok, s8_hid = torch.arange(8, dtype=torch.int64, device="cuda"), torch.randn((8, target.hidden_size), dtype=torch.bfloat16, device="cuda") * 0.3
    d8, t8, _ = graphs.run(s8_tok, s8_hid, torch.full((8,), 16, device="cuda"), torch.arange(2130, 2138, dtype=torch.int32, device="cuda"), [pages_pre[:17]] * 8, step=0)
    assert d8.shape[0] == 8 and t8.shape == (8,)
    proposer._feedback_buffers()["pending"].zero_()
    for b_fb in (3, 8):
        steps_fb = 4
        fb_norm = torch.randn((b_fb * steps_fb, target.hidden_size), dtype=torch.bfloat16, device="cuda")
        fb_toks = torch.arange(b_fb * steps_fb, dtype=torch.int64, device="cuda")
        fb_pages = torch.full((b_fb * steps_fb,), 2140, dtype=torch.int32, device="cuda")
        proposer.feedback_device(FeatureRequest(), torch.full((b_fb,), 2105, dtype=torch.int64, device="cuda"),
                                 torch.zeros((b_fb,), dtype=torch.int32, device="cuda"), torch.full((b_fb,), 2, dtype=torch.int64, device="cuda"),
                                 steps_fb, norm=fb_norm, tokens=fb_toks, pages=fb_pages)
    assert torch.equal(head.kv.k[0][2150], untouched_k) and torch.equal(head.kv.page_aux["idx.0"][2150], untouched_idx)
