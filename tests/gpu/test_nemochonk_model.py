"""GPU parity & integration tests for NemoChonk model, packing/aliasing, caches, CUDA graphs M=1..144, spec replay, and Pixtral."""

from __future__ import annotations

from dataclasses import replace
import io
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image as PILImage
import pytest
import torch
import torch.nn.functional as F

from hibana.api import media as api_media
from hibana.cache.kv_pool import KvPool
from hibana.cache.ssd import SsdTier, _RowCopy
from hibana.cache.state_pool import StatePool
from hibana.engine import config as engine_config
from hibana.engine.context import ForwardContext
from hibana.engine.contracts import FeatureRequest
from hibana.engine.graphs import DecodeGraphs
from hibana.engine.spec_graphs import RaggedVerifyGraphs, VerifyGraphs
from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner
from hibana.kernels.dsa_indexer import INDEX_NORM_EPS
from hibana.kernels.gdp import AcceptedState
from hibana.kernels.mxfp8 import Mxfp8Linear, quantize_mxfp8
from hibana.kernels.sparse_mqa import write_fp8_kv_cache
from hibana.model.nemochonk.attention import NemoChonkAttention
from hibana.model.nemochonk.gdp import NemoChonkGdp
from hibana.model.nemochonk.model import NemoChonk, load_nemochonk
from hibana.model.nemochonk.vision import PixtralVision
from hibana.model.nemochonk.wide_residual import WideResidualConnection, WideResidualReadout, rms_norm
from hibana.target import NEMOCHONK
from hibana.weights.mistral import dequantize_mxfp8_weight
from tests.gpu._nemochonk_helpers import (
    dequant_mxfp4, init_random_nemochonk, make_pools, make_small_target,
    nemochonk_snapshot_or_skip, pack_mxfp4, ref_clamped_relu2, ref_rms_norm,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _ref_mxfp8_linear(x: torch.Tensor, lin: Mxfp8Linear) -> torch.Tensor:
    q, s = quantize_mxfp8(x.contiguous(), swizzled=False)
    return F.linear(dequantize_mxfp8_weight(q, s, dtype=torch.float32), lin.dequantize())


def _ref_forward_seq(model: NemoChonk, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    target, t, dev = model.target, token_ids.shape[0], token_ids.device
    streams = F.embedding(token_ids, model.tok_embeddings).repeat(1, 3)
    def _wread(s, rl, w):
        return ref_rms_norm((s.float().view(t, 3, -1) * torch.sigmoid(rl).view(1, 3, 1)).sum(dim=1), w, model.norm_eps).to(torch.bfloat16)
    def _wwrite(s, u, conn, extra=None):
        ret = (1.0 - conn.max_forget * torch.sigmoid(-conn.retention_logits)).view(1, 3, 1)
        tot = (u.float() + extra.float()) if extra is not None else u.float()
        return (s.float().view(t, 3, -1) * ret + tot.unsqueeze(1) * (2.0 * torch.sigmoid(conn.write_logits)).view(1, 3, 1)).view(t, -1).to(torch.bfloat16)

    for blk in model.layers:
        entry = streams
        attn_in = _wread(entry, blk.attention_connection.read_logits, blk.attention_norm)
        if blk.layer_type == "linear_attention":
            g = blk.mixer
            qkv, z, db = F.linear(attn_in, g.qkv_weight), F.linear(attn_in, g.z_weight), F.linear(attn_in, g.w_decay_beta)
            decay, beta = db[:, :g.num_v_heads].float(), torch.sigmoid(db[:, g.num_v_heads:].view(t, g.num_v_heads, g.num_householder).float())
            conv = F.conv1d(F.pad(qkv.T.unsqueeze(0).float(), (3, 0)), g.conv_weight.unsqueeze(1).float(), groups=g.conv_dim).squeeze(0).T
            conv = (conv * torch.sigmoid(conv)).to(torch.bfloat16)
            qf, kf, vf = conv.split([g.q_dim, g.k_dim, g.v_dim], dim=-1)
            q, k, v = qf.view(t, g.num_k_heads, g.head_k_dim).float(), kf.view(t, g.num_k_heads, g.num_householder, g.head_k_dim).float(), vf.view(t, g.num_v_heads, g.num_householder, g.head_v_dim).float()
            S, core = torch.zeros((g.num_v_heads, g.head_v_dim, g.head_k_dim), dtype=torch.float32, device=dev), torch.empty((t, g.num_v_heads, g.head_v_dim), dtype=torch.bfloat16, device=dev)
            neg_a, dtb, sc = -torch.exp(g.A_log.float()), g.dt_bias.float(), g.head_k_dim ** -0.5
            for pos in range(t):
                eg = torch.exp(neg_a * F.softplus(decay[pos] + dtb))
                for hv in range(g.num_v_heads):
                    kh = hv // (g.num_v_heads // g.num_k_heads)
                    S[hv] = S[hv] * eg[hv]
                    for u in range(g.num_householder):
                        kn = k[pos, kh, u] * torch.rsqrt((k[pos, kh, u] ** 2).sum() + 1e-6)
                        S[hv] = S[hv] + ((v[pos, hv, u] - S[hv] @ kn) * beta[pos, hv, u])[:, None] * kn[None, :]
                    core[pos, hv] = (S[hv] @ (q[pos, kh] * torch.rsqrt((q[pos, kh] ** 2).sum() + 1e-6) * sc)).to(torch.bfloat16)
            gated = (core.reshape(t, g.output_dim).float() * F.silu(z.float())).view(t, g.num_v_heads, g.head_v_dim)
            ng = (gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + g.eps) * g.o_norm_weight.view(1, g.num_v_heads, g.head_v_dim).float()).reshape(t, g.output_dim).to(torch.bfloat16)
            mixer_out = F.linear(ng, g.out_weight)
        else:
            a = blk.mixer
            q = _ref_mxfp8_linear(attn_in, a.wq).view(t, a.num_heads, a.head_dim)
            tkv, tsl = torch.empty((t, 1, 1, 528), dtype=torch.uint8, device=dev), torch.arange(t, dtype=torch.int32, device=dev)
            write_fp8_kv_cache(_ref_mxfp8_linear(attn_in, a.wk).to(torch.bfloat16).view(t, 1, a.head_dim), _ref_mxfp8_linear(attn_in, a.wv).to(torch.bfloat16).view(t, 1, a.head_dim), tkv, tsl)
            kvd = (tkv[..., :512].contiguous().view(torch.float8_e4m3fn).float().view(t, 4, 128) * tkv[..., 512:].contiguous().view(torch.float32).view(t, 4, 1)).view(t, 2, 256)
            k, v, idx = kvd[:, 0], kvd[:, 1], a.indexer
            kw = F.linear(attn_in, idx.wk_weights_proj)
            kn = F.layer_norm(kw[:, :idx.head_dim].float(), (idx.head_dim,), idx.k_norm_weight.float(), idx.k_norm_bias.float(), eps=INDEX_NORM_EPS)
            qi = _ref_mxfp8_linear(F.layer_norm(attn_in.float(), (target.hidden_size,), idx.q_input_norm_weight.float(), idx.q_input_norm_bias.float(), eps=INDEX_NORM_EPS).to(torch.bfloat16), idx.wq_b).view(t, idx.n_heads, idx.head_dim)
            def _u8(xf):
                sc = (((xf.abs().amax(dim=-1).clamp_min(1e-10) / 448.0).view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
                return (xf / sc[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float(), sc
            qif, qis = _u8(qi)
            kif, kis = _u8(kn)
            wis, ao = kw[:, idx.head_dim:].float() * qis * idx.weights_scale, torch.empty((t, a.num_heads, a.head_dim), dtype=torch.bfloat16, device=dev)
            for pos in range(t):
                sel = torch.topk((torch.einsum("hd,jd->jh", qif[pos], kif[:pos+1]).clamp_min(0.0) * wis[pos][None, :]).sum(-1) * kis[:pos+1], idx.topk).indices if pos + 1 > idx.topk else slice(None, pos + 1)
                ao[pos] = (torch.softmax((q[pos] @ k[sel].T) * (a.head_dim ** -0.5), dim=-1) @ v[sel]).to(torch.bfloat16)
            mixer_out = _ref_mxfp8_linear(ao.reshape(t, -1), a.wo).to(torch.bfloat16)
        if blk.ffn_connection is None:
            streams = _wwrite(entry, mixer_out, blk.attention_connection)
            continue
        smid = _wwrite(entry, mixer_out, blk.attention_connection)
        fin = _wread(smid, blk.ffn_connection.read_logits, blk.ffn_norm)
        if blk.dense_ffn is not None:
            streams = _wwrite(smid, _ref_mxfp8_linear(ref_clamped_relu2(_ref_mxfp8_linear(fin, blk.dense_ffn.w1).to(torch.bfloat16), blk.dense_ffn.clamp_scale), blk.dense_ffn.w2).to(torch.bfloat16), blk.ffn_connection)
        else:
            moe = blk.shortcut_moe
            mi = _wread(entry, moe.shortcut_moe_reader.logits, moe.shortcut_moe_pre_norm)
            sc = torch.sigmoid(F.linear(mi.float(), moe.gate_weight.float()))
            tids = torch.topk(sc + moe.router_biases[None, :], moe.topk, dim=-1).indices
            rw = sc.gather(-1, tids)
            tw = (rw / rw.sum(-1, keepdim=True)) * moe.routed_scale
            lat = F.linear(mi, moe.routed_expert_down_proj)
            lat_f = dequantize_mxfp8_weight(*quantize_mxfp8(lat.contiguous(), swizzled=False), dtype=torch.float32) if t > 16 else lat.float()
            w1d, w2d, mo = dequant_mxfp4(moe.w1, moe.s1).float(), dequant_mxfp4(moe.w2, moe.s2).float(), torch.zeros_like(lat, dtype=torch.float32)
            for ti in range(t):
                for ki in range(moe.topk):
                    eid = int(tids[ti, ki].item())
                    eh = ref_clamped_relu2(F.linear(lat_f[ti:ti+1], w1d[eid]).to(torch.bfloat16), moe.clamp_scale)
                    ehf = dequantize_mxfp8_weight(*quantize_mxfp8(eh.contiguous(), swizzled=False), dtype=torch.float32) if t > 16 else eh.float()
                    mo[ti:ti+1] += tw[ti, ki] * F.linear(ehf, w2d[eid])
            ro = F.linear(ref_rms_norm(mo.to(torch.bfloat16), moe.routed_expert_norm, moe.eps).to(torch.bfloat16), moe.routed_expert_up_proj)
            sh = _ref_mxfp8_linear(ref_clamped_relu2(_ref_mxfp8_linear(fin, moe.shared_experts.w1).to(torch.bfloat16), moe.shared_experts.clamp_scale), moe.shared_experts.w2).to(torch.bfloat16)
            streams = _wwrite(smid, sh, blk.ffn_connection, extra=ro)
    normed = _wread(streams, model.wide_residual_readout.logits, model.norm)
    return normed, F.linear(normed.float(), model.output_weight.float())


def _make_mock_executor(model: NemoChonk, kv_pool: KvPool, state_pool: StatePool, max_context: int, max_batch: int = 16):
    geom = AttentionGeometry.of_target(model.target, page_size=1, kv_dtype=kv_pool.dtype)
    assert geom.use_flashinfer is False
    return SimpleNamespace(model=model, target=model.target, device=model.device, kv_pool=kv_pool, state_pool=state_pool,
                           attention=AttentionPlanner(geom), extras=model.forward_extras(), max_batch=max_batch, max_context=max_context, mrope=False, spec=None)


def test_prefill_chunked_and_sparse_selecting_parity():
    target = make_small_target(pattern="M-M*EM-", max_context=4096)
    model = init_random_nemochonk(target, seed=99)
    for blk in model.layers:
        if blk.shortcut_moe is not None:
            blk.shortcut_moe.router_biases.data.copy_(torch.linspace(-2.0, 2.0, blk.shortcut_moe.num_experts, device="cuda"))
    extras = model.forward_extras()
    assert extras.topk == target.indexer_budget
    kv_pool, state_pool = make_pools(model, num_pages=2400, num_slots=6)
    tokens = torch.randint(0, target.vocab_size, (192,), device="cuda", dtype=torch.int64)
    _, ref_logits = _ref_forward_seq(model, tokens)
    pages, slot, slot_c, slot_ckpt = kv_pool.alloc(192), state_pool.alloc(), state_pool.alloc(), state_pool.alloc()
    out_full = model.forward(tokens, ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(192, device="cuda"),
                                                    pages=pages, slot=slot, prefix_len=0, seq_len=192, checkpoint_positions=[64], checkpoint_slots=[slot_ckpt],
                                                    extras=extras.for_prefill([(None, 0, 192, pages)])))
    assert _cos(model.logits(out_full["norm"]), ref_logits) > 0.997
    for c0, c1 in ((0, 64), (64, 128), (128, 192)):
        out_c = model.forward(tokens[c0:c1], ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(c0, c1, device="cuda"),
                                                            pages=pages[c0:c1], slot=slot_c, prefix_len=c0, seq_len=64,
                                                            extras=extras.for_prefill([(None, c0, 64, pages[:c1])])))
    torch.testing.assert_close(model.logits(out_c["norm"])[-1], model.logits(out_full["norm"])[-1], rtol=1e-1, atol=2.5e-1)
    kv_pool.free(pages)
    L = 2120
    t_long, p_long, s_long = torch.randint(0, target.vocab_size, (L,), device="cuda"), kv_pool.alloc(L), state_pool.alloc()
    assert extras.variant([(0, 2000, p_long[:2000])]) == "dense" and extras.variant([(2000, 119, p_long[:2119])]) == "selecting"
    model.forward(t_long[:2000], ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(2000, device="cuda"), pages=p_long[:2000], slot=s_long, prefix_len=0, seq_len=2000, extras=extras.for_prefill([(None, 0, 2000, p_long[:2000])])))
    out_p2 = model.forward(t_long[2000:L-1], ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(2000, L-1, device="cuda"), pages=p_long[2000:L-1], slot=s_long, prefix_len=2000, seq_len=L-2001, extras=extras.for_prefill([(None, 2000, L-2001, p_long[:L-1])])))
    out_d = model.forward(t_long[L-1:L], ForwardContext(mode="decode", kv_pool=kv_pool, state_pool=state_pool, positions=torch.tensor([L-1], device="cuda"), slots=torch.tensor([s_long], dtype=torch.int32, device="cuda"), out_pages=p_long[L-1:L], batch_size=1, extras=extras.for_decode([None], [(L-1, 1, p_long[:L])])))
    _, ref_long = _ref_forward_seq(model, t_long)
    assert _cos(model.logits(out_p2["norm"])[-1], ref_long[L-2]) > 0.998 and _cos(model.logits(out_d["norm"])[0], ref_long[L-1]) > 0.997


@pytest.mark.parametrize("variant", ["dense", "selecting"])
def test_decode_and_verify_cuda_graphs_m1_to_144_and_accepted_state(variant):
    max_ctx = 2200 if variant == "selecting" else 256
    target = make_small_target(pattern="M*EM-", max_context=max_ctx)
    model = init_random_nemochonk(target, seed=55)
    kv_pool, state_pool = make_pools(model, num_pages=6000 if variant == "selecting" else 1024, num_slots=24, padding_rows=16)
    ex = _make_mock_executor(model, kv_pool, state_pool, max_context=max_ctx, max_batch=24)
    dg = DecodeGraphs(ex)
    assert dg._ws is None and "dense" in dg.variants and "selecting" in dg.variants
    dg.capture(log=None)
    proposer = SimpleNamespace(requirements=SimpleNamespace(features=FeatureRequest()))
    replay = AcceptedState(state_pool, 24, 6, target.linear_num_key_heads, target.linear_num_householder)
    spec_ns = SimpleNamespace(ex=ex, device=model.device, k=5, steps=6, proposer=proposer, inter_ssm={}, replay=replay,
                              conv_windows={lid: torch.zeros((24, 6, target.conv_dim, 3), dtype=torch.bfloat16, device=model.device) for lid in state_pool.layer_ids}, aux_windows={})
    vg = VerifyGraphs(spec_ns, depth=5, sizes=(1, 12, 24))
    assert vg._ws is None
    vg.capture(log=None)
    with pytest.raises(ValueError, match="HIBANA_SPEC_POLICY=budget"):
        RaggedVerifyGraphs(spec_ns, {1: (4,), 2: (4, 8)})

    ctx_len = 2080 if variant == "selecting" else 32
    pages, slot = kv_pool.alloc(ctx_len + 8), state_pool.alloc()
    model.forward(torch.randint(0, target.vocab_size, (ctx_len,), device="cuda"), ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(ctx_len, device="cuda"), pages=pages[:ctx_len], slot=slot, prefix_len=0, seq_len=ctx_len, extras=ex.extras.for_prefill([(None, 0, ctx_len, pages[:ctx_len])])))
    saved_conv, saved_ssm = state_pool.conv_all[:, slot].clone(), state_pool.ssm_all[:, slot].clone()
    tok, out_p = int(torch.randint(0, target.vocab_size, (1,)).item()), pages[ctx_len : ctx_len + 1]
    eager_d = model.logits(model.forward(torch.tensor([tok], device="cuda"), ForwardContext(mode="decode", kv_pool=kv_pool, state_pool=state_pool, positions=torch.tensor([ctx_len], device="cuda"), slots=torch.tensor([slot], dtype=torch.int32, device="cuda"), out_pages=out_p, batch_size=1, extras=ex.extras.for_decode([None], [(ctx_len, 1, pages[:ctx_len+1])])))["norm"]).clone()
    state_pool.conv_all[:, slot].copy_(saved_conv)
    state_pool.ssm_all[:, slot].copy_(saved_ssm)
    graph_d = dg.run([tok], [ctx_len], [slot], out_p, [pages[:ctx_len + 1]], side=([], []), variant=variant)
    assert graph_d.dtype == torch.float32
    torch.testing.assert_close(graph_d, eager_d, rtol=1e-4, atol=1e-4)

    v_toks, v_pos, v_pages, kv_all = torch.randint(0, target.vocab_size, (6,), device="cuda"), torch.arange(ctx_len + 1, ctx_len + 7, device="cuda"), pages[ctx_len + 1 : ctx_len + 7], [pages[:ctx_len + 7]]
    _, _, _, _, gv = vg.run(v_toks.repeat(24), v_pos.repeat(24), v_pages.repeat(24), torch.full((24,), slot, dtype=torch.int32, device="cuda"), [kv_all[0]] * 24, side=([], None, [], None), variant=variant)
    assert gv.shape == (144, target.vocab_size) and gv.dtype == torch.float32 and torch.isfinite(gv).all()
    state_pool.ssm_all[:, 0].zero_()
    replay.run(state_pool, torch.tensor([slot], dtype=torch.int32, device="cuda"), torch.tensor([2], dtype=torch.int32, device="cuda"))
    assert torch.equal(state_pool.ssm_all[:, 0], torch.zeros_like(state_pool.ssm_all[:, 0]))


def test_accepted_state_ring_uses_scratch_and_padding_isolation():
    target = make_small_target(pattern="M-")
    model = init_random_nemochonk(target, seed=88)
    kv_pool, state_pool = make_pools(model, num_pages=64, num_slots=2)
    slot_v = state_pool.alloc()
    assert state_pool.ssm_all.shape[1] == 2
    state_pool.conv_all[:, slot_v].normal_(0, 0.2)
    state_pool.ssm_all[:, slot_v].normal_(0, 0.2)
    saved_conv, saved_ssm = state_pool.conv_all[:, slot_v].clone(), state_pool.ssm_all[:, slot_v].clone()
    steps, accept_n = 4, 2
    replay = AcceptedState(state_pool, batch=2, steps=steps, key_heads=target.linear_num_key_heads, num_householder=3)
    cw = {lid: torch.zeros((1, steps, target.conv_dim, 3), dtype=torch.bfloat16, device="cuda") for lid in state_pool.layer_ids}
    toks, pages = torch.randint(0, target.vocab_size, (steps,), device="cuda"), kv_pool.alloc(steps)
    out_v = model.forward(toks, ForwardContext(mode="verify", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(steps, device="cuda"), pages=pages, seq_len=steps, seq_slots=torch.tensor([slot_v], dtype=torch.int32, device="cuda"), seq_lens=[steps], verify_steps=steps, verify_scratch=torch.zeros(1, dtype=torch.int32, device="cuda"), verify_replay=replay.layer_inputs, verify_conv_windows=cw, extras=model.forward_extras().for_verify([None], toks[1:].unsqueeze(0), [(0, steps, pages)])))
    replay.run(state_pool, torch.tensor([slot_v], dtype=torch.int32, device="cuda"), torch.tensor([accept_n], dtype=torch.int32, device="cuda"))
    for lid in state_pool.layer_ids:
        state_pool.conv[lid][slot_v].copy_(cw[lid][0, accept_n - 1])
    c_conv, c_ssm = state_pool.conv_all[:, slot_v].clone(), state_pool.ssm_all[:, slot_v].clone()
    state_pool.conv_all[:, slot_v].copy_(saved_conv)
    state_pool.ssm_all[:, slot_v].copy_(saved_ssm)
    for t in range(accept_n):
        out_d = model.forward(toks[t:t+1], ForwardContext(mode="decode", kv_pool=kv_pool, state_pool=state_pool, positions=torch.tensor([t], device="cuda"), slots=torch.tensor([slot_v], dtype=torch.int32, device="cuda"), out_pages=pages[t:t+1], batch_size=1, extras=model.forward_extras().for_decode([None], [(t, 1, pages[:t+1])])))
        torch.testing.assert_close(out_v["norm"][t], out_d["norm"][0], rtol=1e-4, atol=1e-4)
    assert torch.equal(c_conv, state_pool.conv_all[:, slot_v]) and torch.equal(state_pool.ssm_all[:, 0], torch.zeros_like(state_pool.ssm_all[:, 0]))
    torch.testing.assert_close(c_ssm, state_pool.ssm_all[:, slot_v], rtol=1e-6, atol=1e-6)


def test_packing_linears_9_aliasing_zero_uma_and_e2e_parity():
    target = make_small_target(pattern="M-*E", max_context=512, hidden_size=256, moe_intermediate_size=128, moe_latent_size=128)
    model = init_random_nemochonk(target, seed=333)
    assert len(dict(model.linears())) == 9
    toks = torch.randint(0, target.vocab_size, (36,), device="cuda", dtype=torch.int64)
    _, ref_logits = _ref_forward_seq(model, toks)
    free_before = torch.cuda.mem_get_info()[0]
    for blk in model.layers:
        if isinstance(blk.mixer, NemoChonkGdp):
            blk.mixer.pack_fused_projections(trunk="bf16")
            assert blk.mixer.qkvzdb_weight is not None
        elif isinstance(blk.mixer, NemoChonkAttention):
            blk.mixer.pack_fused_projections()
        if blk.shortcut_moe is not None:
            blk.shortcut_moe.swizzle_scales_inplace()
            assert blk.shortcut_moe.scales_swizzled is True
    assert (free_before - torch.cuda.mem_get_info()[0]) < (32 << 20)
    kv_pool, state_pool = make_pools(model, num_pages=128, num_slots=2)
    pages = kv_pool.alloc(36)
    out_p = model.forward(toks[:32], ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(32, device="cuda"), pages=pages[:32], slot=state_pool.alloc(), prefix_len=0, seq_len=32, extras=model.forward_extras().for_prefill([(None, 0, 32, pages[:32])])))
    assert _cos(model.logits(out_p["norm"]), ref_logits[:32]) > 0.995

def test_kv_pool_528b_ssd_targets_and_wide_residual_read():
    kv_pool = KvPool(16, torch.device("cuda"), target=NEMOCHONK, padding_rows=4)
    NemoChonk.register_pages(SimpleNamespace(target=NEMOCHONK), kv_pool)
    assert all(kv_pool.k[l].shape == (20, 1, 1, 528) and kv_pool.v[l] is None and kv_pool.page_aux[f"idx.{l}"].shape == (20, 132) for l in kv_pool.layer_ids)
    tier = SsdTier.__new__(SsdTier)
    tier.kv_pool, tier.extra_pages = kv_pool, []
    names = [n for n, _ in tier._kv_targets()]
    assert len(names) == 2 * len(kv_pool.layer_ids) and all(".v" not in n for n in names) and len(_RowCopy(tier._kv_targets(), torch.device("cuda")).names) == len(names)
    streams, w = torch.randn((4, 3 * 256), dtype=torch.bfloat16, device="cuda"), torch.ones(256, dtype=torch.bfloat16, device="cuda")
    assert torch.isfinite(rms_norm(WideResidualConnection().cuda().read(streams), w)).all() and torch.isfinite(rms_norm(WideResidualReadout().cuda().read(streams), w)).all()

def test_pixtral_vision_and_media_expand():
    from hibana.engine import media as engine_media
    pix = PixtralVision(lm_hidden_size=256, hidden_size=128, num_layers=2, num_heads=4, intermediate_size=256).cuda().eval()
    raw_buf = io.BytesIO()
    PILImage.new("RGB", (84, 56), (12, 34, 56)).save(raw_buf, format="PNG")
    rg, cg = pix.grid(84, 56)
    img = api_media.Prepared(digest=b"pixtral-test", tokens=rg * cg, data=raw_buf.getvalue(), grid=(rg, cg))
    ids, moved, eng = api_media.expand([1, 10, 2], 2, [img], pix)
    pids = list(eng[0].ids)
    assert (rg, cg) == (2, 3) and eng[0].image_break == 12 and ids == [1, *pids[:3], 12, *pids[3:], 13, 2] and moved == 9
    assert engine_media.check(ids, eng) == [1, 0, 0, 0, 12, 0, 0, 0, 13, 2]
    enc = engine_media.Encoder(pix, torch.device("cuda"))
    r1, p1 = enc.rows(eng, 0, 6, offset=0)
    r2, p2 = enc.rows(eng, 6, len(ids), offset=0)
    assert r1 == [1, 2, 3, 5] and r2 == [0, 1] and torch.cat(p1 + p2, dim=0).shape == (6, 256)
    assert pix.encode(pix.preprocess(np.random.randint(0, 255, (56, 84, 3), dtype=np.uint8))).shape == (6, 256)


def test_synthetic_two_shard_mistral_loader_and_real_95b(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    import hibana.model.nemochonk.model as nc_model

    target = make_small_target(pattern="M-*E")
    monkeypatch.setattr(nc_model, "SUBLAYER_BLOCKS", (0, 0, 1, 1))
    monkeypatch.setattr(nc_model, "check_config", lambda t, s: {"vision_encoder": {"hidden_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4, "intermediate_size": 256, "patch_size": 14, "spatial_merge_size": 2, "max_image_size": 1540, "rope_theta": 10000.0}})
    h, v, inter = target.hidden_size, target.vocab_size, target.intermediate_size
    qd, kd, vd = target.linear_num_key_heads * target.linear_key_head_dim, target.linear_num_key_heads * target.linear_key_head_dim * 3, target.linear_num_value_heads * target.linear_value_head_dim * 3
    hv, hvd = target.linear_num_value_heads, target.linear_value_head_dim
    aq, akv, iq = target.num_attention_heads * target.head_dim, target.num_kv_heads * target.head_dim, target.indexer_n_heads * target.indexer_head_dim
    bf, fp, qs = lambda sh: (torch.randn(sh) * 0.05).to(torch.bfloat16), lambda sh: torch.randn(sh) * 0.1, lambda n, k: torch.full((n, k // 32), 0.01)

    shard1 = {
        "tok_embeddings.weight": bf((v, h)), "norm.weight": bf((h,)), "wide_residual_readout.read_logit": fp((3,)),
        "layers.0.attention.wq.weight": bf((qd, h)), "layers.0.attention.wk.weight": bf((kd, h)), "layers.0.attention.wv.weight": bf((vd, h)),
        "layers.0.attention.q_conv1d.weight": bf((qd, 1, 4)), "layers.0.attention.k_conv1d.weight": bf((kd, 1, 4)), "layers.0.attention.v_conv1d.weight": bf((vd, 1, 4)),
        "layers.0.attention.w_decay.weight": bf((hv, h)), "layers.0.attention.w_beta.weight": bf((hv * 3, h)), "layers.0.attention.wo_gate.weight": bf((hv * hvd, h)),
        "layers.0.attention.decay.A_log": fp((hv,)), "layers.0.attention.decay.dt_bias": bf((hv,)), "layers.0.attention.o_norm.weight": bf((hvd,)), "layers.0.attention.wo.weight": bf((h, hv * hvd)),
        "layers.1.ffn.ffn.w1.weight": bf((inter, h)), "layers.1.ffn.ffn.w2.weight": bf((h, inter)),
        "layers.2.attention.wq.weight": bf((aq, h)), "layers.2.attention.wk.weight": bf((akv, h)), "layers.2.attention.wv.weight": bf((akv, h)), "layers.2.attention.wo.weight": bf((h, aq)), "layers.2.attention.indexer.wq_b.weight": bf((iq, h)),
    }
    for prefix in ("layers.0.attention", "layers.1.ffn", "layers.2.attention", "layers.2.ffn"):
        shard1[f"{prefix}_norm.weight"] = bf((h,))
        shard1[f"{prefix}_connection.reader.read_logit"], shard1[f"{prefix}_connection.writer.write_logit"], shard1[f"{prefix}_connection.writer.discount.retention_logit"] = fp((3,)), fp((3,)), fp((3,))
    shard2 = {
        "output.weight": bf((v, h)), "layers.1.ffn.ffn.w1.qscale_weight": qs(inter, h), "layers.1.ffn.ffn.w2.qscale_weight": qs(h, inter),
        "layers.2.attention.wq.qscale_weight": qs(aq, h), "layers.2.attention.wk.qscale_weight": qs(akv, h), "layers.2.attention.wv.qscale_weight": qs(akv, h), "layers.2.attention.wo.qscale_weight": qs(h, aq), "layers.2.attention.indexer.wq_b.qscale_weight": qs(iq, h),
        "layers.2.attention.indexer.wk.weight": bf((target.indexer_head_dim, h)), "layers.2.attention.indexer.weights_proj.weight": bf((target.indexer_n_heads, h)),
        "layers.2.attention.indexer.q_input_norm.weight": bf((h,)), "layers.2.attention.indexer.q_input_norm.bias": bf((h,)), "layers.2.attention.indexer.k_norm.weight": bf((target.indexer_head_dim,)), "layers.2.attention.indexer.k_norm.bias": bf((target.indexer_head_dim,)),
        "layers.2.shortcut_moe_reader.read_logit": fp((3,)), "layers.2.shortcut_moe_pre_norm.weight": bf((h,)), "layers.2.gate.weight": bf((target.num_experts, h)), "layers.2.router_biases": fp((target.num_experts,)),
        "layers.2.routed_expert_down_proj.weight": bf((target.moe_latent_size, h)), "layers.2.routed_expert_norm.weight": bf((target.moe_latent_size,)), "layers.2.routed_expert_up_proj.weight": bf((h, target.moe_latent_size)),
        "layers.2.shared_experts.w1.weight": bf((target.shared_expert_intermediate_size, h)), "layers.2.shared_experts.w1.qscale_weight": qs(target.shared_expert_intermediate_size, h),
        "layers.2.shared_experts.w2.weight": bf((h, target.shared_expert_intermediate_size)), "layers.2.shared_experts.w2.qscale_weight": qs(h, target.shared_expert_intermediate_size),
        "mtp_linear.weight": bf((h, 2 * h)), "mtp_linear.qscale_weight": qs(h, 2 * h), "mtp_norm.weight": bf((h,)), "mtp_layers.0.ffn_norm.weight": bf((h,)),
        "vision_encoder.patch_conv.weight": bf((128, 3, 14, 14)), "vision_encoder.ln_pre.weight": bf((128,)), "pre_mm_projector_norm.weight": bf((128,)),
        "patch_merger.merging_layer.weight": bf((128, 512)), "vision_language_adapter.w_in.weight": bf((h, 128)), "vision_language_adapter.w_out.weight": bf((h, h)),
        "vision_encoder.transformer.layers.0.attention_norm.weight": bf((128,)), "vision_encoder.transformer.layers.0.ffn_norm.weight": bf((128,)),
        "vision_encoder.transformer.layers.0.feed_forward.w1.weight": bf((256, 128)), "vision_encoder.transformer.layers.0.feed_forward.w2.weight": bf((128, 256)), "vision_encoder.transformer.layers.0.feed_forward.w3.weight": bf((256, 128)),
    }
    for proj in ("wq", "wk", "wv", "wo"):
        shard2[f"vision_encoder.transformer.layers.0.attention.{proj}.weight"] = bf((128, 128))
    for e in range(target.num_experts):
        shard2[f"layers.2.experts.{e}.w1.weight"], shard2[f"layers.2.experts.{e}.w1.weight_scale"] = pack_mxfp4(bf((target.moe_intermediate_size, target.moe_latent_size)))
        shard2[f"layers.2.experts.{e}.w2.weight"], shard2[f"layers.2.experts.{e}.w2.weight_scale"] = pack_mxfp4(bf((target.moe_latent_size, target.moe_intermediate_size)))
    save_file(shard1, str(tmp_path / "consolidated-00001-of-00002.safetensors"))
    save_file(shard2, str(tmp_path / "consolidated-00002-of-00002.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00002.safetensors" for k in shard1} | {k: "consolidated-00002-of-00002.safetensors" for k in shard2}}))
    with engine_config.using(replace(engine_config.current(), vision=True, w3_decode=False, w3_checkpoint=None)):
        loaded = load_nemochonk(tmp_path, target=target, device="cuda")
    assert loaded.vision is not None and len(dict(loaded.linears())) == 9
    kv_pool, state_pool = make_pools(loaded, num_pages=64, num_slots=2)
    pages = kv_pool.alloc(16)
    logits = loaded.logits(loaded.forward(torch.randint(0, v, (16,), device="cuda"), ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(16, device="cuda"), pages=pages, slot=state_pool.alloc(), prefix_len=0, seq_len=16, extras=loaded.forward_extras().for_prefill([(None, 0, 16, pages)])))["norm"])
    assert logits.shape == (16, v) and logits.dtype == torch.float32 and torch.isfinite(logits).all()


def test_real_95b_checkpoint_load_and_forward():
    _, snap = nemochonk_snapshot_or_skip()
    with engine_config.using(replace(engine_config.current(), w3_decode=False, w3_checkpoint=None)):
        model = load_nemochonk(snap, target=NEMOCHONK, device="cuda")
    kv_pool, state_pool = make_pools(model, num_pages=64, num_slots=2)
    pages = kv_pool.alloc(4)
    logits = model.logits(model.forward(torch.tensor([1, 1024, 2048, 4096], device="cuda"), ForwardContext(mode="prefill", kv_pool=kv_pool, state_pool=state_pool, positions=torch.arange(4, device="cuda"), pages=pages, slot=state_pool.alloc(), prefix_len=0, seq_len=4, extras=model.forward_extras().for_prefill([(None, 0, 4, pages)])))["norm"])
    assert logits.shape == (4, NEMOCHONK.vocab_size) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
