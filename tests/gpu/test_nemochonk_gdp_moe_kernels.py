"""GPU numerical & CUDA-graph tests for NemoChonk K1-K5 (WideResidual/GDP), K8/K12 (MXFP8/FFN), R3/R4, and K9-K10/SM121/R1 (MoE)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hibana.engine import config as engine_config
from hibana.kernels.gdp import AcceptedState
from hibana.kernels.mxfp4_moe import _module, mxfp4_moe, sigmoid_score_route, sigmoid_score_route_budget, swizzle_scales_inplace
from tests.gpu._nemochonk_helpers import dequant_mxfp4, ref_clamped_relu2, ref_rms_norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()

def _cg(fn):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        res = fn()
    g.replay()
    return res

def _ref_gdp(q, k, v, g, beta, h0):
    T, H, K = q.shape
    HV, U, V = v.shape[1:]
    qh = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).repeat_interleave(HV // H, dim=1) * (K ** -0.5)
    kh, vf, state = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).repeat_interleave(HV // H, dim=1), v.float(), h0.clone().float()
    out = torch.empty((T, HV, V), dtype=torch.bfloat16, device=q.device)
    for t in range(T):
        state = state * torch.exp(g[t]).view(HV, 1, 1)
        for u in range(U):
            ku, vu = kh[t, :, u], vf[t, :, u]
            state = state + (beta[t, :, u].unsqueeze(-1) * (vu - (state * ku.unsqueeze(1)).sum(-1))).unsqueeze(-1) * ku.unsqueeze(1)
        out[t] = (state * qh[t].unsqueeze(1)).sum(-1).to(torch.bfloat16)
    return out, state

def _ref_varlen_conv1d(x, w, conv_state, cu, slots=None, has_init=None, activation="silu", pad_slot_id=-1):
    dim, width = w.shape
    state, out, wf = conv_state.clone(), torch.empty_like(x), w.float()
    for b in range(len(cu) - 1):
        s, e, sl = int(cu[b]), int(cu[b + 1]), b if slots is None else int(slots[b])
        if sl == pad_slot_id:
            continue
        seq = torch.cat([state[sl, :, :width-1].float() if (has_init is None or bool(has_init[b])) else torch.zeros((dim, width-1), device=x.device), x[s:e].float().T], dim=1)
        y = sum(seq[:, k : k + (e - s)] * wf[:, k : k + 1] for k in range(width))
        out[s:e] = (F.silu(y) if activation == "silu" else y).T.to(x.dtype)
        if e - s > 0:
            state[sl, :, : width - 1] = seq[:, -(width - 1) :].to(state.dtype)
    return out, state


@pytest.mark.parametrize("T,with_extra", [(1, False), (7, True), (64, True)])
def test_k1_wide_residual_write_dual_read_norm_quant_and_graph(T, with_extra):
    from hibana.kernels.mxfp8 import Mxfp8Linear
    from hibana.kernels.wide_residual import wide_read_norm, wide_write_read_norm
    from hibana.model.nemochonk.wide_residual import WideResidualConnection, rms_norm

    torch.manual_seed(42 + T)
    dev, D, S = "cuda", 3072, 3
    streams, update = torch.randn((T, S * D), dtype=torch.bfloat16, device=dev), torch.randn((T, D), dtype=torch.bfloat16, device=dev)
    extra = torch.randn((T, D), dtype=torch.bfloat16, device=dev) if with_extra else None
    wl, rl_ret, rl1, rl2 = [torch.randn(S, dtype=torch.float32, device=dev) for _ in range(4)]
    w1, w2 = torch.randn(D, dtype=torch.bfloat16, device=dev), torch.randn(D, dtype=torch.bfloat16, device=dev)

    new_s, (out1, (q1, s1)), (out2, _) = wide_write_read_norm(
        streams, rl1, w1, eps1=1e-5, update=update, extra_update=extra, write_logit=wl, retention_logit=rl_ret,
        max_forget=0.1, quantize1=True, read_logit2=rl2, weight2=w2, eps2=1e-5, quantize2=True, swizzle_scales=False,
    )
    ref_s = (streams.float().view(T, S, D) * (1.0 - 0.1 * torch.sigmoid(-rl_ret)).view(1, S, 1)
             + ((update.float() + extra.float()) if extra is not None else update.float()).unsqueeze(1) * (2.0 * torch.sigmoid(wl)).view(1, S, 1)).view(T, S * D).to(torch.bfloat16)
    ref_o1 = ref_rms_norm((ref_s.float().view(T, S, D) * torch.sigmoid(rl1).view(1, S, 1)).sum(1), w1).to(torch.bfloat16)
    ref_o2 = ref_rms_norm((ref_s.float().view(T, S, D) * torch.sigmoid(rl2).view(1, S, 1)).sum(1), w2).to(torch.bfloat16)
    assert (new_s - ref_s).abs().max().item() <= 0.05 and _cos(out1, ref_o1) > 0.9999 and _cos(out2, ref_o2) > 0.9999
    assert q1.dtype == torch.float8_e4m3fn and s1.dtype == torch.uint8

    conn = WideResidualConnection().cuda()
    conn.read_logits.data.copy_(torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float32, device=dev))
    torch.testing.assert_close(rms_norm(conn.read(streams), w1, eps=1e-5), wide_read_norm(streams, conn.read_logits, w1, eps=1e-5), rtol=1e-3, atol=1e-3)
    if T == 7:
        lin = Mxfp8Linear.from_bf16(torch.randn((256, D), dtype=torch.bfloat16, device=dev))
        _, (oe, _), _ = wide_write_read_norm(streams, rl1, w1, update=update, write_logit=wl, retention_logit=rl_ret, quantize1=True, swizzle_scales=True)
        _, (og, (qg, sg)), _ = _cg(lambda: wide_write_read_norm(streams, rl1, w1, update=update, write_logit=wl, retention_logit=rl_ret, quantize1=True, swizzle_scales=True))
        assert torch.equal(og, oe) and _cos(lin(og, prequantized=(qg, sg)), og.float() @ lin.dequantize().T) > 0.999


def test_k1_wide_residual_general_dual_read_determinism():
    from hibana.kernels.wide_residual import wide_write_read_norm

    torch.manual_seed(777)
    dev, D, S, T = "cuda", 2048, 3, 128
    streams = (torch.randn((T, S * D), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    upd = (torch.randn((T, D), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    wl, rl_ret, rl1, rl2 = [torch.randn(S, dtype=torch.float32, device=dev) for _ in range(4)]
    w1 = (1.0 + torch.randn(D, dtype=torch.float32, device=dev) * 0.1).to(torch.bfloat16)
    w2 = (1.0 + torch.randn(D, dtype=torch.float32, device=dev) * 0.1).to(torch.bfloat16)
    ref_s = (streams.float().view(T, S, D) * (1.0 - 0.1 * torch.sigmoid(-rl_ret)).view(1, S, 1)
             + upd.float().unsqueeze(1) * (2.0 * torch.sigmoid(wl)).view(1, S, 1)).to(torch.bfloat16)
    ref_o1 = ref_rms_norm((ref_s.float() * torch.sigmoid(rl1).to(torch.bfloat16).float().view(1, S, 1)).sum(1).to(torch.bfloat16), w1)
    ref_o2 = ref_rms_norm((ref_s.float() * torch.sigmoid(rl2).to(torch.bfloat16).float().view(1, S, 1)).sum(1).to(torch.bfloat16), w2)
    for _ in range(10):
        _, (o1, _), (o2, _) = wide_write_read_norm(
            streams.clone(), rl1, w1, update=upd, write_logit=wl, retention_logit=rl_ret,
            quantize1=True, read_logit2=rl2, weight2=w2, inplace_write=True,
        )
        assert (o1.float() - ref_o1.float()).abs().max().item() <= 0.02 and (o2.float() - ref_o2.float()).abs().max().item() <= 0.02


@pytest.mark.parametrize("B,steps", [(1, 1), (4, 1), (2, 4), (4, 4)])
def test_k2_gdp_decode_prep(B, steps):
    from hibana.kernels.gdp import gdp_decode_prep

    torch.manual_seed(11 + B * 10 + steps)
    dev, conv_dim, h_in, num_heads, u_n = "cuda", 16896, 3072, 24, 3
    n_db, t_total = num_heads * (1 + u_n), B * steps
    x = torch.randn((t_total, conv_dim), dtype=torch.bfloat16, device=dev)
    cs = torch.randn((8, conv_dim, 6), dtype=torch.bfloat16, device=dev)
    conv_w = torch.randn((conv_dim, 4), dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([1, 3, 5, 7][:B], dtype=torch.int32, device=dev)
    hidden, w_db = torch.randn((t_total, h_in), dtype=torch.bfloat16, device=dev), torch.randn((n_db, h_in), dtype=torch.bfloat16, device=dev)
    cw = torch.empty((B, steps, conv_dim, 3), dtype=torch.bfloat16, device=dev) if steps > 1 else None
    snap = cs.clone()
    qkv_out, decay, beta = gdp_decode_prep(x, cs, conv_w, slots, hidden, w_db, num_heads=num_heads, num_householder=u_n, conv_windows=cw, steps=steps)
    assert decay.shape == (t_total, num_heads) and beta.shape == (t_total, num_heads, u_n)
    if steps > 1:
        assert torch.equal(cs, snap)
    for b in range(B):
        sl, s0 = int(slots[b]), b * steps
        hist = snap[sl, :, :3].float()
        for s in range(steps):
            cur = x[s0 + s].float()
            ref_t = F.silu(hist[:, 0] * conv_w[:, 0].float() + hist[:, 1] * conv_w[:, 1].float() + hist[:, 2] * conv_w[:, 2].float() + cur * conv_w[:, 3].float()).to(torch.bfloat16)
            assert (qkv_out[s0 + s] - ref_t).abs().max().item() <= 0.05
            hist = torch.stack([hist[:, 1], hist[:, 2], cur], dim=-1)
            if steps > 1:
                assert torch.equal(cw[b, s], hist.to(torch.bfloat16))


@pytest.mark.parametrize("B,steps", [(2, 1), (3, 4)])
def test_k3_gdp_decode_verify_and_bit_exact_commit(B, steps):
    from hibana.kernels.gdp import gdp_decode, gdp_verify, rms_norm_gated

    torch.manual_seed(21 + B * 10 + steps)
    dev, layers, H, HV, K, V, U = "cuda", 2, 24, 24, 128, 64, 3
    class _MockPool:
        def __init__(self):
            self.ssm_all = torch.randn((layers, 8, HV, V, K), dtype=torch.float32, device=dev) * 0.25
            self.layer_ids = list(range(layers))
    pool = _MockPool()
    slots, T = torch.tensor([1, 4, 6][:B], dtype=torch.int32, device=dev), B * steps
    q, k, v = torch.randn((T, H, K), dtype=torch.bfloat16, device=dev), torch.randn((T, H, U, K), dtype=torch.bfloat16, device=dev), torch.randn((T, HV, U, V), dtype=torch.bfloat16, device=dev)
    decay, beta_l = torch.randn((T, HV), dtype=torch.bfloat16, device=dev), torch.randn((T, HV, U), dtype=torch.bfloat16, device=dev)
    A_log, dt_bias = torch.randn(HV, dtype=torch.float32, device=dev) * 0.5, torch.randn(HV, dtype=torch.bfloat16, device=dev)
    g = -torch.exp(A_log) * F.softplus(decay.float() + dt_bias.float())
    beta = torch.sigmoid(beta_l.float())

    if steps == 1:
        snap = pool.ssm_all[0].clone()
        out = gdp_decode(q, k, v, decay, beta_l, A_log, dt_bias, pool.ssm_all[0], slots)
        for b in range(B):
            ro, rs = _ref_gdp(q[b:b+1], k[b:b+1], v[b:b+1], g[b:b+1], beta[b:b+1], snap[slots[b]])
            assert _cos(out[b], ro[0]) > 0.9999 and (pool.ssm_all[0, slots[b]] - rs).abs().max().item() < 1e-4
        return

    accepted, snap = AcceptedState(pool, B, steps, H, num_householder=U), pool.ssm_all.clone()
    inter = torch.empty((layers, B, steps, HV, V, K), dtype=torch.float32, device=dev)
    for lid in range(layers):
        out = gdp_verify(q, k, v, decay, beta_l, A_log, dt_bias, pool.ssm_all[lid], slots,
                         intermediate_states_buffer=inter[lid], intermediate_state_indices=torch.arange(B, dtype=torch.int32, device=dev),
                         **accepted.layer_inputs[lid])
        assert torch.equal(pool.ssm_all[lid], snap[lid])
        for b in range(B):
            s0, s1 = b * steps, (b + 1) * steps
            ro, rs = _ref_gdp(q[s0:s1], k[s0:s1], v[s0:s1], g[s0:s1], beta[s0:s1], snap[lid, slots[b]])
            assert _cos(out[s0:s1], ro) > 0.9999 and (inter[lid, b, steps - 1] - rs).abs().max().item() < 1e-4
    counts = torch.tensor([1, 3, 2][:B], dtype=torch.int32, device=dev)
    accepted.run(pool, slots, counts)
    for lid in range(layers):
        for b in range(B):
            assert torch.equal(pool.ssm_all[lid, slots[b]], inter[lid, b, int(counts[b]) - 1])
    xg, zg, wg = torch.randn((16, 1536), dtype=torch.bfloat16, device=dev), torch.randn((16, 1536), dtype=torch.bfloat16, device=dev), torch.randn((1536,), dtype=torch.bfloat16, device=dev)
    assert _cos(rms_norm_gated(xg, zg, wg, group_size=64, eps=1e-5),
                ref_rms_norm((xg.float() * F.silu(zg.float())).view(16, 24, 64), wg.view(1, 24, 64)).reshape(16, 1536)) > 0.9999


def test_k2_conv1d_rowmajor_edges_and_16k():
    from hibana.kernels.gdp import causal_conv1d_rowmajor_split

    torch.manual_seed(202)
    dev, dim = "cuda", 512
    x = torch.randn((142, dim + 16), dtype=torch.bfloat16, device=dev)[:, :dim]
    w, cs = torch.randn((dim, 4), dtype=torch.bfloat16, device=dev), torch.randn((8, dim, 5), dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, 1, 1, 3, 6, 135, 142], dtype=torch.int32, device=dev)
    slots, hi = torch.tensor([2, 0, 4, 6, 7, -1], dtype=torch.int32, device=dev), torch.tensor([True, True, False, True, True, True], dtype=torch.bool, device=dev)
    ref_o, ref_s = _ref_varlen_conv1d(x, w, cs, cu, slots=slots, has_init=hi, pad_slot_id=-1)
    qp, kp, vp = [torch.empty((142, d), dtype=torch.bfloat16, device=dev) for d in (128, 256, 128)]
    qo, ko, vo = causal_conv1d_rowmajor_split(x, w, cs, cu, seq_lens_cpu=None, conv_state_indices=slots, has_initial_state=hi, activation="silu", pad_slot_id=-1, q_out=qp, k_out=kp, v_out=vp)
    assert (qo.data_ptr(), ko.data_ptr(), vo.data_ptr()) == (qp.data_ptr(), kp.data_ptr(), vp.data_ptr())
    assert _cos(torch.cat([qo, ko, vo], dim=-1)[:135], ref_o[:135]) > 0.99999 and torch.equal(cs, ref_s)

    # Unaligned scalar fallback (dim=24) + 16K tokens at the served width
    x2, w2, cs2 = torch.randn((135, 27), dtype=torch.bfloat16, device=dev)[:, :24], torch.randn((24, 4), dtype=torch.bfloat16, device=dev), torch.randn((2, 24, 3), dtype=torch.bfloat16, device=dev)
    cu2, hi2 = torch.tensor([0, 5, 135], dtype=torch.int32, device=dev), torch.tensor([True, False], dtype=torch.bool, device=dev)
    r2, rs2 = _ref_varlen_conv1d(x2, w2, cs2, cu2, has_init=hi2)
    q2, k2, v2 = causal_conv1d_rowmajor_split(x2, w2, cs2, cu2, seq_lens_cpu=[5, 130], has_initial_state=hi2, activation="silu", q_dim=5, k_dim=11, v_dim=8)
    assert _cos(torch.cat([q2, k2, v2], dim=-1), r2) > 0.99999 and torch.equal(cs2, rs2)

    t_len, qd16, kd16 = 16384, 3072, 9216
    x16 = torch.randn((t_len, 18528), dtype=torch.bfloat16, device=dev)[:, :16896]
    w16, cs_rm = torch.randn((16896, 4), dtype=torch.bfloat16, device=dev), torch.randn((2, 16896, 3), dtype=torch.bfloat16, device=dev)
    cs0, cu16, sl16, hi16 = cs_rm.clone(), torch.tensor([0, t_len], dtype=torch.int32, device=dev), torch.tensor([1], dtype=torch.int32, device=dev), torch.tensor([True], dtype=torch.bool, device=dev)
    qo16, _, _ = causal_conv1d_rowmajor_split(x16, w16, cs_rm, cu16, seq_lens_cpu=[t_len], conv_state_indices=sl16, has_initial_state=hi16, activation="silu", q_dim=qd16, k_dim=kd16)
    # the conv is per channel: the q columns bound the reference's memory; the state is the last three inputs
    r16, _ = _ref_varlen_conv1d(x16[:, :qd16], w16[:qd16], cs0[:, :qd16], cu16, slots=sl16, has_init=hi16)
    assert _cos(qo16, r16) > 0.9999 and torch.equal(cs_rm[1], x16[-3:].T) and torch.equal(cs_rm[0], cs0[0])


@pytest.mark.parametrize("seq_lens", [[15, 16, 17], [17, 64, 95, 130], [2456]])
def test_k4_gdp_prefill_bt16_gqa_and_stable_numerics(seq_lens):
    from hibana.engine.context import ForwardContext
    from hibana.kernels.gdp_prefill import BT as GDP_BT, gdp_prefill
    from hibana.model.gdn_plan import prepare_gdn_prefill

    torch.manual_seed(501 + sum(seq_lens))
    dev, H, HV, K, V, U = "cuda", 8, 24, 128, 64, 3
    T, bt, chunked = sum(seq_lens), int(GDP_BT), len(seq_lens) == 4
    cu = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))], device=dev, dtype=torch.int32)
    qkv = torch.randn(T, H * K + H * U * K + HV * U * V + 64, device=dev, dtype=torch.bfloat16) * 0.25
    q, k, v = qkv[:, : H * K].view(T, H, K), qkv[:, H * K : H * K + H * U * K].view(T, H, U, K), qkv[:, H * K + H * U * K : H * K + H * U * K + HV * U * V].view(T, HV, U, V)
    g = -F.softplus(torch.randn(T, HV, device=dev, dtype=torch.float32)) * 0.1
    if len(seq_lens) == 3:
        g[0], g[-1] = -100.0, -1e-6
    beta = torch.sigmoid(torch.randn(T, HV, U, device=dev, dtype=torch.float32)) * 0.3
    pool_init = torch.randn(len(seq_lens) + 1, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    slots = torch.arange(len(seq_lens), device=dev, dtype=torch.int32)
    if chunked:
        slots[-1] = -1
    hi = torch.ones(len(seq_lens), device=dev, dtype=torch.bool)
    hi[0] = False
    pool_ho = pool_init.clone()
    ck = {}
    if chunked:  # states after 64 tokens of sequences 2 and 3 and after 128 of sequence 3
        plan = prepare_gdn_prefill(ForwardContext(mode="prefill", kv_pool=None, state_pool=None, positions=cu, cu_seqlens=cu, seq_slots=slots, seq_lens=seq_lens,
                                                  seq_prefix_lens=[0, 64, 64, 64], checkpoint_positions=[128, 128, 192], checkpoint_slots=[0, 0, 0],
                                                  checkpoint_seqs=[2, 3, 3]), T, dev)
        ck = dict(checkpoint_cu_starts=plan.checkpoint_cu_starts, checkpoint_every_n_tokens=plan.checkpoint_interval, checkpoint_count=plan.checkpoint_count)

    torch.cuda.set_sync_debug_mode("error")  # the chunk plan comes from the CPU lengths: nothing is read back
    try:
        res = gdp_prefill(q, k, v, g, beta, initial_state=pool_ho, initial_state_indices=slots,
                          has_initial_state=hi if len(seq_lens) > 1 else None, cu_seqlens=cu if len(seq_lens) > 1 else None,
                          seq_lens_cpu=tuple(seq_lens), stable_numerics=(T >= 2000), **ck)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    out, hc = res if chunked else (res, None)
    ref_hc = []
    for b in range(len(seq_lens)):
        s0, s1, live = int(cu[b]), int(cu[b + 1]), int(slots[b]) >= 0
        rs = pool_init[slots[b]] if live and (len(seq_lens) == 1 or bool(hi[b])) else torch.zeros((HV, V, K), device=dev)
        ref_out = []
        for a in range(s0, s1, bt):  # a chunk at a time: the chunk states are the state entering each chunk
            e = min(a + bt, s1)
            ref_hc.append(rs)
            ro, rs = _ref_gdp(q[a:e], k[a:e], v[a:e], g[a:e], beta[a:e], rs)
            ref_out.append(ro)
        assert _cos(out[s0:s1], torch.cat(ref_out)) > 0.9995 and (not live or _cos(pool_ho[slots[b]], rs) > 0.9995)
    if chunked:
        chunk0 = [sum((n + bt - 1) // bt for n in seq_lens[:i]) for i in range(len(seq_lens))]
        want = torch.stack([ref_hc[chunk0[i] + local // bt] for i, local in ((2, 64), (3, 64), (3, 128))])
        assert hc.shape[0] == 3 and hc.dtype == torch.float32 and _cos(hc, want) > 0.9999
        torch.testing.assert_close(pool_ho[-2:], pool_init[-2:])
    if len(seq_lens) == 1:  # a short prefill after a long one releases the long one's workspaces
        from hibana.kernels.gdp_prefill import _GDP_WORKSPACE_POOL
        held = _GDP_WORKSPACE_POOL[q.device].numel()
        gdp_prefill(q[:16], k[:16], v[:16], g[:16], beta[:16], stable_numerics=(T >= 2000))
        assert _GDP_WORKSPACE_POOL[q.device].numel() < held


@pytest.mark.parametrize("fast", [False, True])
def test_k4_gdp_prefill_checkpoint_restore_is_bitwise(fast):
    from types import SimpleNamespace

    from hibana.engine.context import ForwardContext
    from hibana.model.nemochonk.gdp import NemoChonkGdp

    torch.manual_seed(7)
    dev, T, C = "cuda", 200, 128
    layer = NemoChonkGdp(0, 256, 8, 24, 128, 64).to(dev)
    for p in layer.parameters():
        if p.dtype == torch.bfloat16:
            p.data.normal_(0, 0.05)
    layer.A_log.data.uniform_(-2, 0)
    layer.o_norm_weight.data.fill_(1.0)
    x = torch.randn(T, 256, device=dev, dtype=torch.bfloat16)
    pool = SimpleNamespace(conv={0: torch.zeros(3, layer.conv_dim, 3, device=dev, dtype=torch.bfloat16)}, ssm={0: torch.zeros(3, 24, 64, 128, device=dev)})
    profile = dict(accept_default="4:0.5", accept_soft=0.5) if fast else dict(accept_default="off", accept_soft=0.0)
    with engine_config.using(engine_config.current().replace(stable_numerics=False, **profile)):
        out = layer.prefill(x, ForwardContext(mode="prefill", kv_pool=None, state_pool=pool, positions=torch.arange(T, device=dev), slot=0, seq_len=T,
                                              checkpoint_positions=[C], checkpoint_slots=[1]))
        pool.conv[0][2], pool.ssm[0][2] = pool.conv[0][1], pool.ssm[0][1]
        tail = layer.prefill(x[C:], ForwardContext(mode="prefill", kv_pool=None, state_pool=pool, positions=torch.arange(C, T, device=dev), slot=2,
                                                   seq_len=T - C, prefix_len=C))
    assert torch.equal(pool.ssm[0][2], pool.ssm[0][0]) and torch.equal(pool.conv[0][2], pool.conv[0][0]) and torch.equal(tail, out[C:])


@pytest.mark.parametrize("T", [1, 34, 2048, 16384])
@pytest.mark.parametrize("HV", [24, 32])
def test_k4_gdp_g_beta_fused_parity_and_cuda_graph(T: int, HV: int):
    from hibana.kernels.gdp_prefill import gdp_g_beta_fused

    torch.manual_seed(613 + T + HV)
    dev, U = "cuda", 3
    pack = torch.randn(T, HV + HV * U + 4, device=dev, dtype=torch.bfloat16) * 5.0
    decay, beta_logits = pack[:, :HV], pack[:, HV : HV + HV * U].view(T, HV, U)
    A_log, dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.5, torch.randn(HV, device=dev, dtype=torch.float32) * 0.5
    if T >= 4:
        decay[0, 0], decay[1, 0] = 30.0, -30.0
    g_ref, b_ref = -torch.exp(A_log.float()) * F.softplus(decay.float() + dt_bias.float()), torch.sigmoid(beta_logits.float())
    g_got, b_got = gdp_g_beta_fused(decay, beta_logits, A_log, dt_bias)
    assert g_got.dtype == torch.float32 and b_got.dtype == torch.float32 and (g_got - g_ref).abs().max().item() < 1e-5 and (b_got - b_ref).abs().max().item() < 1e-5
    if T == 34 and HV == 32:
        go, bo = _cg(lambda: gdp_g_beta_fused(decay, beta_logits, A_log, dt_bias))
        assert (go - g_ref).abs().max().item() < 1e-5 and (bo - b_ref).abs().max().item() < 1e-5


def test_k8_k12_r3_r4_mxfp8_router_rmsnorm_and_95b_dims(monkeypatch):
    from hibana.kernels.gdp_prefill import gdp_prefill
    from hibana.kernels.mxfp8 import Mxfp8Linear, dense_clamped_relu2_ffn, mxfp8_small_m_cuda, quantize_mxfp8
    from hibana.model.nemochonk.moe import NemoChonkShortcutMoe
    from hibana.model.nemochonk.wide_residual import rms_norm

    torch.manual_seed(2026)
    dev, D, I = "cuda", 3072, 12288
    w1, w2 = Mxfp8Linear.from_bf16(torch.randn((I, D), dtype=torch.bfloat16, device=dev) * 0.25), Mxfp8Linear.from_bf16(torch.randn((D, I), dtype=torch.bfloat16, device=dev) * 0.25)
    head = Mxfp8Linear.from_bf16(torch.randn((512, D), dtype=torch.bfloat16, device=dev) * 0.25)
    with engine_config.using(engine_config.current().replace(moe_keep=0, moe_budget=0)):
        moe = NemoChonkShortcutMoe(D, 512, 10, 4096, 768, enable_budget=False).to(dev)
    moe.gate_weight.data.normal_(0, 0.02)

    for M in (1, 8, 24, 64, 144):
        x = torch.randn((M, D), dtype=torch.bfloat16, device=dev)
        y32 = head(x, out_dtype=torch.float32)
        assert y32.dtype == torch.float32 and _cos(y32, x.float() @ head.dequantize().T) > 0.998
        if M <= 32:
            assert _cos(w1.forward_relu2(x, 16.0), ref_clamped_relu2(x.float() @ w1.dequantize().T, 16.0)) > 0.9999
        else:
            xq, xs = quantize_mxfp8(x, swizzled=True)
            assert _cos(head.forward_quantized(xq, xs, out_dtype=torch.float32), x.float() @ head.dequantize().T) > 0.998
        r_mm = torch.mm(x, moe.gate_weight.t(), out_dtype=torch.float32)
        assert r_mm.dtype == torch.float32 and _cos(r_mm, F.linear(x.float(), moe.gate_weight.float())) > 0.9999
        if M in (8, 72, 144):
            gr, gf = _cg(lambda: (torch.mm(x, moe.gate_weight.t(), out_dtype=torch.float32), dense_clamped_relu2_ffn(x, w1, w2, 16.0)))
            assert torch.equal(gr, r_mm) and torch.isfinite(gf).all()

    from hibana.kernels import w3
    w3_lin = Mxfp8Linear.from_bf16(torch.randn((256, D), dtype=torch.bfloat16, device=dev) * 0.25)
    plain, w3_lin.w3 = Mxfp8Linear(w3_lin.weight, w3_lin.weight_scale), w3.pack(w3_lin.dequantize(), w3.DEFAULT_CODEBOOK)
    with engine_config.using(engine_config.current().replace(w3_decode=True)):
        for M in (64, 65):  # the attached 3-bit copy serves w3.NARROW_ROWS rows, as the model's explicit 3-bit calls
            x = torch.randn((M, D), dtype=torch.bfloat16, device=dev)
            assert torch.equal(w3_lin(x), w3.w3_linear(x, w3_lin.w3) if M <= w3.NARROW_ROWS else plain(x))

    wq, wk = Mxfp8Linear.from_bf16(torch.randn((256, D), dtype=torch.bfloat16, device=dev) * 0.25), Mxfp8Linear.from_bf16(torch.randn((256, D), dtype=torch.bfloat16, device=dev) * 0.25)
    wqkv = Mxfp8Linear.fuse([wq, wk])
    v0 = wqkv.slice(0, 256)
    assert v0.weight.data_ptr() == wqkv.weight.data_ptr() and v0.weight_scale_swizzled.data_ptr() == wqkv.weight_scale_swizzled.data_ptr()
    xr, rw = torch.randn((16, D), dtype=torch.bfloat16, device=dev), torch.randn(D, dtype=torch.bfloat16, device=dev)
    assert _cos(rms_norm(xr, rw, 1e-5), ref_rms_norm(xr, rw)) > 0.9999 and mxfp8_small_m_cuda(xr[:1], head.weight, head.weight_scale).shape == (1, 512)
    sk_lin, sk_x = Mxfp8Linear.from_bf16(torch.randn((1544, 256), dtype=torch.bfloat16, device=dev) * 0.25), torch.randn((16, 256), dtype=torch.bfloat16, device=dev)
    assert _cos(sk_lin(sk_x), sk_x.float() @ sk_lin.dequantize().T) > 0.998
    p95 = torch.zeros(1, 24, 64, 128, dtype=torch.float32, device=dev)
    assert torch.isfinite(gdp_prefill(torch.randn(32, 8, 128, dtype=torch.bfloat16, device=dev) * 0.25, torch.randn(32, 8, 3, 128, dtype=torch.bfloat16, device=dev) * 0.25,
                                      torch.randn(32, 24, 3, 64, dtype=torch.bfloat16, device=dev) * 0.25, -F.softplus(torch.randn(32, 24, device=dev)) * 0.1,
                                      torch.sigmoid(torch.randn(32, 24, 3, device=dev)) * 0.3, initial_state=p95, initial_state_indices=torch.zeros(1, dtype=torch.int32, device=dev))).all()


def test_k8_mxfp8_sm121_staged_and_bf16_staged_parity():
    from hibana.kernels.mxfp8 import (
        Mxfp8Linear,
        clamped_relu2,
        clamped_relu2_mxfp8,
        mxfp8_small_m_cuda,
        mxfp8_sm121_gemm_cuda,
        quantize_mxfp8,
        quantize_mxfp8_linear_cuda,
        sm121_enabled,
    )

    torch.manual_seed(2027)
    dev = "cuda"
    # 1. Bit-exactness of quant_mxfp8_linear_cuda vs Triton quantize_mxfp8(swizzled=False)
    for M, K in ((1, 3072), (17, 768), (32, 4096), (64, 3072)):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 2.0
        if M >= 2:
            x[0].zero_()
        q_cu, s_cu = quantize_mxfp8_linear_cuda(x)
        q_tr, s_tr = quantize_mxfp8(x, swizzled=False)
        assert torch.equal(s_cu, s_tr) and torch.equal(q_cu.view(torch.uint8), q_tr.view(torch.uint8))

    # 2. 100%-BF16-act staged TC kernel across M=4..32, aligned & odd N, BF16/FP32, with/without clamped_relu2
    for M, N, K in ((4, 768, 3072), (8, 4096, 3072), (16, 515, 256), (17, 3072, 768), (32, 768, 3072)):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        lin = Mxfp8Linear.from_bf16(torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.05)
        ref = x.float() @ lin.dequantize().T
        for act in (False, True):
            exp = ref_clamped_relu2(ref, 16.0) if act else ref
            for odt in (torch.bfloat16, torch.float32):
                got = mxfp8_small_m_cuda(x, lin.weight, lin.weight_scale, act_relu2=act, clamp_scale=16.0, out_dtype=odt)
                assert got.dtype == odt and _cos(got, exp) > 0.9995

    if not sm121_enabled():
        return

    # 3. Native SM121 MXFP8 staged kernel (M=1..64): parity vs torch._scaled_mm & bit-exact fused clamped_relu2->MXFP8
    for M, N, K in ((1, 4096, 3072), (16, 512, 3072), (17, 768, 3072), (32, 4096, 3072), (33, 3072, 768), (64, 512, 3072), (64, 3072, 4096)):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        lin = Mxfp8Linear.from_bf16(torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.05)
        xq_sw, xs_sw = quantize_mxfp8(x, swizzled=True)
        xq_l, xs_l = quantize_mxfp8_linear_cuda(x)
        ref_bf16 = lin.forward_quantized(xq_sw, xs_sw, out_dtype=torch.bfloat16)
        ref_fp32 = lin.forward_quantized(xq_sw, xs_sw, out_dtype=torch.float32)
        got_bf16 = lin.forward_quantized(xq_l, xs_l, out_dtype=torch.bfloat16)
        got_fp32 = lin.forward_quantized(xq_l, xs_l, out_dtype=torch.float32)
        assert got_bf16.dtype == torch.bfloat16 and got_fp32.dtype == torch.float32
        assert (got_bf16.float() - ref_bf16.float()).norm() / ref_bf16.float().norm().clamp_min(1e-6) < 1e-3
        assert (got_fp32 - ref_fp32).norm() / ref_fp32.norm().clamp_min(1e-6) < 1e-3
        # Fused clamped_relu2 -> BF16 (out_mode=2) and fused clamped_relu2 -> MXFP8 (out_mode=3)
        r2_bf16, _ = mxfp8_sm121_gemm_cuda(xq_l, xs_l, lin.weight, lin.weight_scale, out_mode=2, clamp_scale=16.0)
        assert _cos(r2_bf16, clamped_relu2(got_bf16, 16.0)) > 0.99999
        hq_exp, hs_exp = clamped_relu2_mxfp8(got_bf16, clamp_scale=16.0, swizzled=False)
        hq_got, hs_got = _cg(lambda: lin.forward_quantized_relu2_mxfp8(xq_l, xs_l, clamp_scale=16.0))
        assert torch.equal(hs_got, hs_exp) and torch.equal(hq_got.view(torch.uint8), hq_exp.view(torch.uint8))


def test_k8_mxfp8_sm121_and_bf16_edge_cases_and_pdl_graph_coherence():
    from hibana.kernels.mxfp8 import (
        Mxfp8Linear,
        mxfp8_small_m_cuda,
        mxfp8_sm121_gemm_cuda,
        quantize_mxfp8_linear_cuda,
        sm121_enabled,
    )
    from hibana.kernels.wide_residual import wide_write_read_norm

    torch.manual_seed(2028)
    dev = torch.device("cuda")

    # Empty M=0 / N=0 / K=0 and clamp_scale validation
    x8 = torch.randn((8, 128), dtype=torch.bfloat16, device=dev)
    wq = torch.zeros((64, 128), dtype=torch.float8_e4m3fn, device=dev)
    ws = torch.full((64, 4), 127, dtype=torch.uint8, device=dev)
    assert mxfp8_small_m_cuda(x8[:0], wq, ws).shape == (0, 64)
    assert mxfp8_small_m_cuda(x8, wq[:0], ws[:0]).shape == (8, 0)
    y_k0 = mxfp8_small_m_cuda(
        torch.empty((8, 0), dtype=torch.bfloat16, device=dev),
        torch.empty((33, 0), dtype=torch.float8_e4m3fn, device=dev),
        torch.empty((33, 0), dtype=torch.uint8, device=dev),
    )
    assert y_k0.shape == (8, 33) and (y_k0 == 0).all()
    xq0, xs0 = quantize_mxfp8_linear_cuda(x8[:0])
    assert xq0.shape == (0, 128) and xs0.shape == (0, 4)
    with pytest.raises(RuntimeError):
        mxfp8_small_m_cuda(x8, wq, ws, act_relu2=True, clamp_scale=0.0)

    # Odd/tail N, short K (KC < STAGES - 1), small_tc fallback (K%128==64), e8m0 weight scales, unaligned slice views
    for m, n, k in ((5, 1, 128), (5, 2, 256), (9, 63, 64), (16, 1025, 384), (17, 31, 256)):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.5
        lin = Mxfp8Linear.from_bf16(torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.1)
        got = mxfp8_small_m_cuda(x, lin.weight, lin.weight_scale.view(torch.float8_e8m0fnu), act_relu2=True, clamp_scale=8.0)
        assert _cos(got, ref_clamped_relu2(x.float() @ lin.dequantize().T, 8.0)) > 0.999
    x_sl = torch.randn((20, 300), dtype=torch.bfloat16, device=dev)[3:19, 3:259]
    lin_sl = Mxfp8Linear.from_bf16(torch.randn((67, 256), dtype=torch.bfloat16, device=dev) * 0.1)
    assert _cos(mxfp8_small_m_cuda(x_sl, lin_sl.weight, lin_sl.weight_scale), x_sl.float() @ lin_sl.dequantize().T) > 0.999

    if not sm121_enabled():
        return

    # SM121 empty M=0/N=0, clamp_scale validation, 3D prequantized, and empty forward_quantized_relu2_mxfp8
    for om in (0, 1, 2, 3):
        o0, os0 = mxfp8_sm121_gemm_cuda(xq0, xs0, wq, ws, out_mode=om)
        assert o0.shape == (0, 64) and os0.shape == ((0, 2) if om == 3 else (0,))
    with pytest.raises(RuntimeError):
        mxfp8_sm121_gemm_cuda(torch.zeros((8, 128), dtype=torch.float8_e4m3fn, device=dev),
                              torch.full((8, 4), 127, dtype=torch.uint8, device=dev), wq, ws, out_mode=2, clamp_scale=0.0)
    lin64 = Mxfp8Linear.from_bf16(torch.randn((64, 128), dtype=torch.bfloat16, device=dev) * 0.1)
    x3 = torch.randn((4, 8, 128), dtype=torch.bfloat16, device=dev)
    xq3, xs3 = quantize_mxfp8_linear_cuda(x3.reshape(-1, 128))
    y3 = lin64(x3, prequantized=(xq3.view(4, 8, 128), xs3.view(4, 8, 4)))
    assert y3.shape == (4, 8, 64) and _cos(y3, x3.float() @ lin64.dequantize().T) > 0.998
    qe, se = lin64.forward_quantized_relu2_mxfp8(xq3[:0], xs3[:0])
    assert qe.shape == (0, 64) and se.shape == (0, 2)

    # Repeated CUDA-graph PDL replays with wildly varying magnitudes: verifies coherent xs/hs reads across steps
    T, D, S, H_FFN = 48, 3072, 3, 1536
    st_in = torch.randn((T, S * D), dtype=torch.bfloat16, device=dev)
    upd_in = torch.randn((T, D), dtype=torch.bfloat16, device=dev)
    r_l, w_l, ret_l = torch.randn(S, device=dev), torch.randn(S, device=dev), torch.randn(S, device=dev)
    nw = torch.ones(D, dtype=torch.bfloat16, device=dev)
    w1 = Mxfp8Linear.from_bf16(torch.randn((H_FFN, D), dtype=torch.bfloat16, device=dev) * 0.1)
    w2 = Mxfp8Linear.from_bf16(torch.randn((D, H_FFN), dtype=torch.bfloat16, device=dev) * 0.1)

    def _pdl_chain(st, upd):
        _, (_, q1), _ = wide_write_read_norm(
            st, r_l, nw, update=upd, write_logit=w_l, retention_logit=ret_l,
            store_normed1=False, quantize1=True, swizzle_scales=False, inplace_write=False,
        )
        hq, hs = w1.forward_quantized_relu2_mxfp8(*q1, clamp_scale=16.0)
        return w2.forward_quantized(hq, hs)

    _ = _pdl_chain(st_in, upd_in)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_y = _pdl_chain(st_in, upd_in)
    for mag in (0.01, 20.0, 0.05, 50.0, 0.002):
        ns, nu = torch.randn_like(st_in) * mag, torch.randn_like(upd_in) * mag
        st_in.copy_(ns)
        upd_in.copy_(nu)
        g.replay()
        assert torch.equal(g_y.view(torch.uint16), _pdl_chain(ns.clone(), nu.clone()).view(torch.uint16))


@pytest.mark.parametrize("batch,steps,keep,budget,per_req,n_live", [(4, 6, 4, 48, 16, None), (8, 6, 4, 48, 16, None), (1, 1, 2, 18, 16, None),
                                                                 (16, 4, 6, 128, 24, 9), (16, 4, 6, 128, 24, 11), (16, 4, 6, 128, 24, 13)])
def test_k10_route_budget_strict_skew_and_negative_underflow(batch, steps, keep, budget, per_req, n_live):
    dev, r, e, k = "cuda", batch * steps, 512, 10
    torch.manual_seed(700 + r)
    logits = torch.full((r, e), -6.0, dtype=torch.bfloat16, device=dev)
    for req in range(batch):
        for s in range(steps):
            base = (req * 17 + s * 3) % (e - k)
            logits[req * steps + s, base : base + k] = 4.0 + torch.linspace(0.5, 0.05, k, device=dev, dtype=torch.bfloat16)
    bias, slots = torch.randn((e,), dtype=torch.float32, device=dev) * 0.05, torch.arange(1, batch + 1, dtype=torch.int32, device=dev)
    if batch >= 4:
        slots[-1 if n_live is None else n_live:] = 0
    min_keep = None if n_live is None else 2
    ids, wts = sigmoid_score_route_budget(logits, bias, k, keep, budget, routed_scale=3.16, slots=slots, steps=steps, per_request=per_req, min_cap=16, strict=True, min_keep=min_keep)
    if n_live is not None:  # a padded call guarantees what the live requests alone would get (6, 5, 4 here)
        guar = max(2, min(keep, 2 * min(budget, per_req * n_live) // (n_live * steps)))
        ids_g, wts_g = sigmoid_score_route_budget(logits, bias, k, guar, budget, routed_scale=3.16, slots=slots, steps=steps, per_request=per_req, min_cap=16, strict=True)
        assert torch.equal(ids, ids_g) and torch.equal(wts, wts_g)
    live = torch.repeat_interleave(slots != 0, steps)
    assert len(set(ids[live].reshape(-1).tolist()) - {e}) <= budget
    for row in range(r):
        assert (torch.all(ids[row] == e) and torch.all(wts[row] == 0.0)) if not live[row] else (abs(wts[row].sum().item() - 3.16) < 1e-3)
    if batch == 1:
        ids_n, wts_n = sigmoid_score_route_budget(torch.full((8, e), -50.0, dtype=torch.bfloat16, device=dev), torch.zeros((e,), device=dev), k, 2, 16, routed_scale=3.16, strict=True)
        assert len(set(ids_n.reshape(-1).tolist()) - {e}) <= 16 and torch.isfinite(wts_n).all()


@pytest.mark.parametrize("strict,budget", [(False, 48), (True, 48), (True, 24), (True, 12)])
def test_budget_route_matches_torch_reference_and_graph(strict, budget):
    """The budget kernels against the rule in torch. Within the cap the call's set is every real row's top `keep`,
    filled by summed score; past it, strict keeps every top-1 and fills from the top-`keep` (24), or keeps the
    top-1s with the largest summed score (12), where a row left without an expert takes its best in the set."""
    dev = torch.device("cuda")
    torch.manual_seed(1600 + int(strict) * 10 + budget)
    r, e, k, keep, steps, cand = 24, 512, 10, 2, 6, 20
    logits, bias, slots = torch.randn((r, e), dtype=torch.bfloat16, device=dev) * 1.5, torch.randn((e,), dtype=torch.float32, device=dev) * 0.02, torch.tensor([1, 1, 1, 0], dtype=torch.int32, device=dev)
    real = torch.repeat_interleave(slots != 0, steps)
    sc = 1.0 / (1.0 + torch.exp(-logits.float()))
    order = torch.sort(sc + bias, dim=-1, descending=True, stable=True).indices[:, :cand]  # the lower id wins a tie
    csc = sc.gather(1, order)

    def union(n):
        return torch.zeros(e, dtype=torch.bool, device=dev).index_fill_(0, order[real, :n].reshape(-1), True)

    core, top1 = union(keep), union(1)
    score = torch.zeros(e, device=dev).index_add_(0, order[real, :k].reshape(-1), csc[real, :k].reshape(-1))
    cap = min(budget, max(16, 16 * int((slots != 0).sum())))
    if not strict or int(core.sum()) <= cap:
        forced, elig, need = core, ~core & (score > 0), cap - int(core.sum())
    elif int(top1.sum()) <= cap:
        forced, elig, need = top1, core & ~top1, cap - int(top1.sum())
    else:
        forced, elig, need = torch.zeros_like(core), top1, cap
    assert (int(core.sum()) > cap, int(top1.sum()) > cap) == (budget < 48, budget < 24)
    ranked = torch.sort(torch.where(elig, score, -1.0), descending=True, stable=True).indices[: max(need, 0)]
    chosen = forced.index_fill(0, ranked[elig[ranked]], True)
    ref_ids, ref_w = torch.full((r, k), e, dtype=torch.int32, device=dev), torch.zeros((r, k), device=dev)
    for row in torch.nonzero(real).flatten().tolist():
        pull = chosen[order[row]]
        n = min(int(pull.sum()), k)
        ref_ids[row, :n], ref_w[row, :n] = order[row][pull][:k], csc[row][pull][:k] / csc[row][pull][:k].sum() * 3.16
        if strict and n == 0:
            ref_ids[row, 0], ref_w[row, 0] = torch.where(chosen, sc[row] + bias, -torch.inf).argmax(), 3.16

    call = lambda: sigmoid_score_route_budget(logits, bias, k, keep, budget, routed_scale=3.16, slots=slots, steps=steps, per_request=16, min_cap=16, strict=strict)
    ids, w = call()
    g_ids, g_w = _cg(call)
    assert torch.equal(ids, ref_ids) and torch.allclose(w, ref_w, atol=1e-5, rtol=1e-5) and torch.equal(g_ids, ids) and torch.equal(g_w, w)


@pytest.mark.parametrize("M", [1, 4, 8, 9, 24, 72, 144])
def test_k9_mxfp4_moe_preswizzle_sm121_row0_and_zero_sync_graphs(M, monkeypatch):
    dev, e, k, inter, topk = torch.device("cuda"), 64 if M >= 72 else 512, 768, 4096, 10
    torch.manual_seed(900 + M)
    x = torch.randn((M, k), dtype=torch.bfloat16, device=dev) * 0.25
    slots = torch.ones((M,), dtype=torch.int32, device=dev)
    if M > 1:
        slots[-1] = 0
    ids, wts = sigmoid_score_route(torch.randn((M, e), dtype=torch.float32, device=dev), topk=topk, routed_scale=3.16, slots=slots)
    w1, s1_lin = torch.randint(0, 256, (e, inter, k // 2), dtype=torch.uint8, device=dev), torch.randint(123, 128, (e, inter, k // 32), dtype=torch.uint8, device=dev)
    w2, s2_lin = torch.randint(0, 256, (e, k, inter // 2), dtype=torch.uint8, device=dev), torch.randint(123, 128, (e, k, inter // 32), dtype=torch.uint8, device=dev)
    s1_swz, s2_swz = s1_lin.clone(), s2_lin.clone()
    swizzle_scales_inplace(s1_swz)
    swizzle_scales_inplace(s2_swz)

    out_swz = mxfp4_moe(x, ids, wts, w1, s1_swz, w2, s2_swz, clamp_scale=16.0, scales_swizzled=True)
    out_lin = mxfp4_moe(x, ids, wts, w1, s1_lin, w2, s2_lin, clamp_scale=16.0, scales_swizzled=False)
    live = slice(0, M - 1) if M > 1 else slice(0, M)
    assert _cos(out_swz[live], out_lin[live]) >= 0.9999 and (M == 1 or torch.all(out_swz[-1] == 0))
    if M == 9:
        y1 = mxfp4_moe(x[:1], ids[:1], wts[:1], w1, s1_swz, w2, s2_swz, clamp_scale=16.0, scales_swizzled=True)
        y4 = mxfp4_moe(x[:4], ids[:4], wts[:4], w1, s1_swz, w2, s2_swz, clamp_scale=16.0, scales_swizzled=True)
        assert _cos(out_swz[live], out_lin[live]) >= 0.996 and torch.equal(y1[0], y4[0])
    if M == 24:  # exact keeps BF16 activations at every row count, so a row's result does not depend on the call's rows
        y8, y12 = (mxfp4_moe(x[:n], ids[:n], wts[:n], w1, s1_swz, w2, s2_swz, scales_swizzled=True, allow_w4a8=n > 8) for n in (8, 12))
        assert torch.equal(_cg(lambda: mxfp4_moe(x[:12], ids[:12], wts[:12], w1, s1_swz, w2, s2_swz, scales_swizzled=True, allow_w4a8=False))[:8], y8)
        assert not torch.equal(y12[:8], y8)  # E4M3 activations above 8 rows (fast, throughput)

    out_g = _cg(lambda: mxfp4_moe(x, ids, wts, w1, s1_swz, w2, s2_swz, clamp_scale=16.0, scales_swizzled=True))
    assert torch.equal(out_g, out_swz)
    if M in (8, 72, 144):
        out_pad = _cg(lambda: mxfp4_moe(x, torch.full((M, topk), e, dtype=torch.int32, device=dev), torch.zeros((M, topk), device=dev), w1, s1_swz, w2, s2_swz, scales_swizzled=True))
        assert torch.all(out_pad == 0)
    if M == 1:
        ref = sum(float(wts[0, j]) * (ref_clamped_relu2((x.float() @ dequant_mxfp4(w1[int(ids[0, j])], s1_lin[int(ids[0, j])]).float().T).to(torch.bfloat16), 16.0).float() @ dequant_mxfp4(w2[int(ids[0, j])], s2_lin[int(ids[0, j])]).float().T)[0] for j in range(topk))
        assert _cos(out_lin[0], ref) >= 0.996
        # w1's output is rounded to BF16 before the activation, as prefill's BF16 GEMM output is: w1 row 0 = [1.5, 0.5],
        # w2 row 0 = [1], so the output is the activation of 1.5 * 1.34375 + 0.5 * 0.046875 (4.125 without the round)
        xa = torch.zeros((1, 128), dtype=torch.bfloat16, device=dev)
        xa[0, :2] = torch.tensor([1.34375, 0.046875])
        wa, wb, sa = torch.zeros((2, 128, 64), dtype=torch.uint8, device=dev), torch.zeros((2, 128, 64), dtype=torch.uint8, device=dev), torch.full((2, 128, 4), 127, dtype=torch.uint8, device=dev)
        wa[0, 0, 0], wb[0, 0, 0] = 0x13, 0x02
        ya = mxfp4_moe(xa, torch.zeros((1, 1), dtype=torch.int32, device=dev), torch.ones((1, 1), device=dev), wa, sa, wb, sa)
        assert ya[0, 0].item() == ref_clamped_relu2(torch.tensor([2.0390625]).to(torch.bfloat16), 16.0).item() == 4.0625


@pytest.mark.parametrize("M", [512, 2048])
def test_prefill_sm121_fused_up_quant_parity_and_graph(M):
    from flashinfer.gemm import group_gemm_mxfp4_nt_groupwise

    dev = torch.device("cuda")
    if torch.cuda.get_device_capability(dev)[0] != 12:
        pytest.skip("SM12x-only fused CuTe DSL up+quant test")
    e, k, inter, topk = 512, 768, 4096, 10
    torch.manual_seed(1400 + M)
    x = torch.randn((M, k), dtype=torch.bfloat16, device=dev) * 0.1
    ids = torch.stack([torch.randperm(e, device=dev, dtype=torch.int32)[:topk] for _ in range(M)])
    wts = torch.rand((M, topk), dtype=torch.float32, device=dev)
    w1, s1 = torch.randint(0, 256, (e, inter, k // 2), dtype=torch.uint8, device=dev), torch.randint(120, 129, (e, inter, k // 32), dtype=torch.uint8, device=dev)
    w2, s2 = torch.randint(0, 256, (e, k, inter // 2), dtype=torch.uint8, device=dev), torch.randint(120, 129, (e, k, inter // 32), dtype=torch.uint8, device=dev)
    swizzle_scales_inplace(s1)
    swizzle_scales_inplace(s2)

    mod = _module()
    m_indptr, sf_off, tok_idx, r_exp, r_loc, where, _, sf_rows = mod.mxfp4_plan_padded4(ids, e)
    aq, a_sf = mod.grouped_quant_mxfp8_cuda(x, tok_idx, r_exp, r_loc, sf_off, sf_rows, False, 16.0, m_indptr)
    h_ref = group_gemm_mxfp4_nt_groupwise(aq, w1, a_sf, s1, m_indptr, tile_m=128, tile_n=128, tile_k=128, swap_ab=True, out_dtype=torch.bfloat16)
    hq, h_sf = mod.grouped_quant_mxfp8_cuda(h_ref, tok_idx, r_exp, r_loc, sf_off, sf_rows, True, 16.0, m_indptr)
    y_ref = group_gemm_mxfp4_nt_groupwise(hq, w2, h_sf, s2, m_indptr, tile_m=128, tile_n=64, tile_k=128, swap_ab=True, out_dtype=torch.bfloat16)
    ref = mod.mxfp4_combine_sorted_cuda(y_ref, where.view(M, topk), wts, k)
    eager = mxfp4_moe(x, ids, wts, w1, s1, w2, s2, clamp_scale=16.0, scales_swizzled=True)
    assert _cos(eager, ref) >= 0.999
    assert _cos(_cg(lambda: mxfp4_moe(x, ids, wts, w1, s1, w2, s2, clamp_scale=16.0, scales_swizzled=True)), eager) >= 0.99999


def test_shortcut_moe_pack_fused_projections_fp8():
    from hibana.model.nemochonk.moe import NemoChonkShortcutMoe

    dev, (h, e, inter, latent, topk) = torch.device("cuda"), (3072, 64, 4096, 768, 10)
    torch.manual_seed(1501)
    moe = NemoChonkShortcutMoe(hidden_size=h, num_experts=e, topk=topk, moe_intermediate_size=inter, latent_size=latent, enable_budget=False).to(dev)
    for p, sh in ((moe.gate_weight, (e, h)), (moe.routed_expert_down_proj, (latent, h)), (moe.routed_expert_up_proj, (h, latent))):
        p.data.copy_(torch.randn(sh, dtype=torch.bfloat16, device=dev) * 0.02)
    moe.ensure_expert_buffers(dev)
    for p, lo, hi in ((moe.w1, 0, 256), (moe.s1, 123, 128), (moe.w2, 0, 256), (moe.s2, 123, 128)):
        p.copy_(torch.randint(lo, hi, p.shape, dtype=torch.uint8, device=dev))
    moe.swizzle_scales_inplace()
    moe.pack_fused_projections("bf16")
    xs = {m: torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5 for m in (1, 4, 6, 9, 24, 48, 64)}
    ref = {m: moe.forward_routed(x) for m, x in xs.items()}
    moe.pack_fused_projections("fp8")
    assert all(_cos(moe.forward_routed(x), ref[m]) >= 0.99 for m, x in xs.items())
    warm9 = moe.forward_routed(xs[9])
    assert torch.equal(_cg(lambda: moe.forward_routed(xs[9])), warm9)
