"""Targeted GPU regression tests for NemoChonk kernel fusions, drafter graphs, and cost-aware spec policies."""
from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_relaxed_accept_match_matches_reference(dtype):
    from hibana.kernels.accept_match import relaxed_accept_match

    dev = "cuda"
    torch.manual_seed(0)
    b, k, v = 8, 6, 4096
    logits = torch.randn((b, k, v), dtype=dtype, device=dev) * 3.0
    z = logits.argmax(dim=-1)
    y = z.clone()
    y[0, 1] = (z[0, 1] + 1) % v
    y[1, 2] = logits[1, 2].topk(2).indices[1]
    logits[1, 2, y[1, 2]] = logits[1, 2, z[1, 2]] - 0.25  # within margin 0.5, rank 2 -> relaxed accept
    y[2, 3] = logits[2, 3].topk(3).indices[2]
    logits[2, 3, y[2, 3]] = logits[2, 3, z[2, 3]] - 0.10  # rank 3 > topk 2 -> reject
    relax = torch.tensor(
        [[2.0] * (b // 2) + [0.0] * (b - b // 2), [0.5] * (b // 2) + [0.0] * (b - b // 2)],
        dtype=torch.float32, device=dev,
    )

    got = relaxed_accept_match(y, z, logits, relax)
    ref = y == z
    for i in range(b):
        rk, margin = int(relax[0, i].item()), float(relax[1, i].item())
        if rk <= 1:
            continue
        for j in range(k):
            if ref[i, j]:
                continue
            row = logits[i, j].float()
            zv, yv = row[z[i, j]], row[y[i, j]]
            if (zv - yv) <= margin and int((row > yv).sum().item()) < rk:
                ref[i, j] = True
    assert torch.equal(got, ref)

    # Subnormal logits must not flush to zero (requires compiling accept_match without --use_fast_math).
    if dtype == torch.float32:
        sub = torch.full((1, 1, 64), -1.0, dtype=torch.float32, device=dev)
        sub[0, 0, 0] = 3e-40  # subnormal FP32 > 0
        sub[0, 0, 1] = 2e-40  # strictly smaller subnormal
        sub[0, 0, 2] = 1e-40  # strictly smaller subnormal
        z_sub = torch.tensor([[0]], dtype=torch.int64, device=dev)
        y_sub = torch.tensor([[2]], dtype=torch.int64, device=dev)
        # rank(y=2) is 2 (both 3e-40 and 2e-40 are > 1e-40); with top-k=2, must reject!
        r_sub = torch.tensor([[2.0], [1.0]], dtype=torch.float32, device=dev)
        assert not relaxed_accept_match(y_sub, z_sub, sub, r_sub)[0, 0].item()


def test_wide_write_read_norm_w3_and_linear_scales():
    from hibana.kernels import w3
    from hibana.kernels.wide_residual import wide_write_read_norm

    dev = "cuda"
    torch.manual_seed(1)
    t, d = 16, 3072
    streams = torch.randn((t, 3 * d), dtype=torch.bfloat16, device=dev) * 0.2
    upd = torch.randn((t, d), dtype=torch.bfloat16, device=dev) * 0.1
    wl = torch.randn((3,), dtype=torch.float32, device=dev)
    rl = torch.randn((3,), dtype=torch.float32, device=dev)
    r1 = torch.randn((3,), dtype=torch.float32, device=dev)
    r2 = torch.randn((3,), dtype=torch.float32, device=dev)
    w1 = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    w2 = torch.randn((d,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

    ns_ref, (o1_ref, _), (o2_ref, _) = wide_write_read_norm(
        streams, r1, w1, update=upd, write_logit=wl, retention_logit=rl,
        read_logit2=r2, weight2=w2, quantize1=False, quantize2=False,
    )
    q1_ref, s1_ref = w3.quant_groups(o1_ref)

    ns_got, (o1_got, pq1), (o2_got, pq2) = wide_write_read_norm(
        streams, r1, w1, update=upd, write_logit=wl, retention_logit=rl,
        read_logit2=r2, weight2=w2, store_normed1=True, quantize1="w3",
        store_normed2=False, quantize2=True, swizzle_scales=False,
    )
    assert torch.equal(ns_ref, ns_got)
    assert torch.equal(o1_ref, o1_got)
    assert pq1 is not None and torch.equal(pq1[0].view(torch.uint8), q1_ref.view(torch.uint8))
    assert torch.equal(pq1[1], s1_ref)
    assert o2_got is None and pq2 is not None and pq2[1].shape == (t, d // 32) and pq2[1].dtype == torch.uint8


def test_gdp_recurrence_w3_and_commit_conv_raw_bit_exact():
    from hibana.kernels import gdp

    dev = "cuda"
    torch.manual_seed(2)
    h, hv, k, v, u = 24, 24, 128, 64, 3
    for inplace, (b, t_s) in [(True, (3, 1)), (False, (4, 5)), (False, (2, 6))]:
        h_ref = torch.randn((b + 2, hv, v, k), dtype=torch.float32, device=dev) * 0.1
        h_got = h_ref.clone()
        q = torch.randn((b * t_s, h, k), dtype=torch.bfloat16, device=dev) * 0.1
        kk = torch.randn((b * t_s, h, u, k), dtype=torch.bfloat16, device=dev) * 0.1
        vv = torch.randn((b * t_s, hv, u, v), dtype=torch.bfloat16, device=dev) * 0.1
        z = torch.randn((b * t_s, hv * v), dtype=torch.bfloat16, device=dev) * 0.1
        ow = torch.randn((hv * v,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        decay = torch.randn((b * t_s, hv), dtype=torch.bfloat16, device=dev) * 0.1
        beta = torch.randn((b * t_s, hv, u), dtype=torch.bfloat16, device=dev) * 0.1
        a_log = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.1
        dt_bias = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.1
        slots = torch.tensor([i + 1 if i < b - 1 else -1 for i in range(b)], dtype=torch.int32, device=dev)
        if inplace:
            o_ref = gdp.gdp_decode(q, kk, vv, decay, beta, a_log, dt_bias, h_ref, slots)
            qr, sr = gdp.rms_norm_gated_w3(o_ref.reshape(b * t_s, hv * v), z, ow, group_size=64, eps=1e-5)
            qg, sg = gdp.gdp_recurrence_w3(q, kk, vv, z, ow, decay, beta, a_log, dt_bias, h_got, slots, inplace_update=True, eps=1e-5)
            assert torch.equal(h_ref, h_got)
        else:
            rk1 = torch.zeros((b, h, t_s, u, k), dtype=torch.bfloat16, device=dev)
            rv1 = torch.zeros((b, hv, t_s, u, v), dtype=torch.bfloat16, device=dev)
            rg1 = torch.zeros((b, hv, t_s), dtype=torch.float32, device=dev)
            rb1 = torch.zeros((b, hv, t_s, u), dtype=torch.float32, device=dev)
            rk2, rv2, rg2, rb2 = rk1.clone(), rv1.clone(), rg1.clone(), rb1.clone()
            ri = torch.arange(b, dtype=torch.int32, device=dev)
            o_ref = gdp.gdp_verify(
                q, kk, vv, decay, beta, a_log, dt_bias, h_ref, slots,
                intermediate_state_indices=ri, cache_ring=True,
                replayssm_rawk=rk1, replayssm_rawv=rv1, replayssm_g=rg1, replayssm_beta=rb1,
            )
            qr, sr = gdp.rms_norm_gated_w3(o_ref.reshape(b * t_s, hv * v), z, ow, group_size=64, eps=1e-5)
            qg, sg = gdp.gdp_recurrence_w3(
                q, kk, vv, z, ow, decay, beta, a_log, dt_bias, h_got, slots,
                inplace_update=False, eps=1e-5, intermediate_state_indices=ri, cache_ring=True,
                replayssm_rawk=rk2, replayssm_rawv=rv2, replayssm_g=rg2, replayssm_beta=rb2,
            )
            assert torch.equal(rk1, rk2) and torch.equal(rv1, rv2) and torch.equal(rg1, rg2) and torch.equal(rb1, rb2)
        assert torch.equal(qr.view(torch.uint8), qg.view(torch.uint8)) and torch.equal(sr, sg)

    # 2. AcceptedState(compact_conv=True) gdp_commit_conv_raw matches compact_conv=False reference!
    from types import SimpleNamespace

    layers, n_slots, batch, steps, dim = 4, 8, 4, 5, 192
    conv_ref = torch.randn((layers, n_slots, dim, 3), dtype=torch.bfloat16, device=dev)
    conv_got = conv_ref.clone()
    ssm_dummy = torch.zeros((layers, n_slots, 4, 4, 4), dtype=torch.float32, device=dev)
    pool_ref = SimpleNamespace(conv_all=conv_ref, ssm_all=ssm_dummy, layer_ids=list(range(layers)))
    pool_got = SimpleNamespace(conv_all=conv_got, ssm_all=ssm_dummy, layer_ids=list(range(layers)))
    raw_x = torch.randn((layers, batch, steps, dim), dtype=torch.bfloat16, device=dev)
    # Build full [layers, batch, steps, dim, 3] reference conv_windows via sliding window from initial conv_ref.
    slots_c = torch.tensor([1, 3, 5, 0], dtype=torch.int32, device=dev)
    counts_c = torch.tensor([1, 3, 5, 0], dtype=torch.int32, device=dev)
    conv_win_ref = torch.zeros((layers, batch, steps, dim, 3), dtype=torch.bfloat16, device=dev)
    for bi in range(batch):
        s_id = int(slots_c[bi].item())
        cur = conv_ref[:, s_id].clone()  # [layers, dim, 3]
        for st_i in range(steps):
            cur = torch.cat([cur[:, :, 1:], raw_x[:, bi, st_i, :].unsqueeze(-1)], dim=-1)
            conv_win_ref[:, bi, st_i] = cur
    # Compact buffer packs raw_x into the leading [layers, batch * steps * dim] view of conv_windows_all.
    conv_win_compact = torch.zeros((layers, batch, steps, dim, 3), dtype=torch.bfloat16, device=dev)
    compact_view = conv_win_compact.as_strided((layers, batch, steps, dim), (conv_win_compact.stride(0), steps * dim, dim, 1))
    compact_view.copy_(raw_x)
    st_ref = gdp.AcceptedState(pool_ref, batch, steps, 4, 3, compact_conv=False)
    st_got = gdp.AcceptedState(pool_got, batch, steps, 4, 3, compact_conv=True)
    assert st_ref.commit_conv(pool_ref, conv_win_ref, slots_c, counts_c)
    assert st_got.commit_conv(pool_got, conv_win_compact, slots_c, counts_c)
    assert torch.equal(conv_ref, conv_got)


def test_shortlist_rescore_sorted_and_dsa_coal128_and_nf12_fp32():
    from hibana.kernels import dsa_indexer, nf12, shortlist_rescore

    dev = "cuda"
    torch.manual_seed(3)
    # 1. shortlist_rescore sorted descending + tie / -0.0 / negative NaN / FP8 / MXFP8 / row_map / validation
    for r in (8, 16, 32):
        logits = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
        logits[1, 10:30] = 4.0
        logits[2, 0] = torch.tensor(-0.0, dtype=torch.bfloat16, device=dev)
        logits[2, 1] = torch.tensor(0.0, dtype=torch.bfloat16, device=dev)
        logits[3, 5] = torch.tensor(-float("nan"), dtype=torch.bfloat16, device=dev)
        x = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
        w = torch.randn((2048, 512), dtype=torch.bfloat16, device=dev)
        cand, exact = shortlist_rescore.shortlist_rescore(logits, x, w, None, None, r)
        assert torch.all(exact[:, :-1] >= exact[:, 1:])
        assert 5 in cand[3].tolist()  # -NaN matches torch.topk(largest=True) ordering (0xFFFF)
        for row_i in (0, 2, 3):
            ref_c = logits[row_i:row_i + 1].topk(r, dim=-1).indices
            ref_e = torch.bmm(w[ref_c].float(), x[row_i:row_i + 1].float().unsqueeze(-1)).squeeze(-1)
            ref_v, ref_o = ref_e.topk(r, dim=-1)
            assert torch.allclose(exact[row_i], ref_v[0], atol=1e-4, rtol=1e-4)
            assert torch.equal(cand[row_i], ref_c.gather(-1, ref_o)[0])

    # FP8 + MXFP8 + row_map + out-of-range weight guard
    logits_s = torch.randn((2, 1024), dtype=torch.bfloat16, device=dev)
    x_s = torch.randn((2, 256), dtype=torch.bfloat16, device=dev)
    w_fp8 = (torch.randn((1024, 256), device=dev) * 0.5).to(torch.float8_e4m3fn)
    c_f8, e_f8 = shortlist_rescore.shortlist_rescore(logits_s, x_s, w_fp8, None, None, 16)
    ref_f8_c = logits_s.topk(16, dim=-1).indices
    ref_f8_e = torch.bmm(w_fp8[ref_f8_c].float(), x_s.float().unsqueeze(-1)).squeeze(-1).topk(16, dim=-1).values
    assert torch.allclose(e_f8, ref_f8_e, atol=1e-3, rtol=1e-3)

    row_map = torch.randperm(1024, dtype=torch.int64, device=dev)
    w_mxfp8 = (torch.randn((1024, 256), device=dev) * 0.5).to(torch.float8_e4m3fn)
    sc_mxfp8 = torch.full((1024, 256 // 32), 127, dtype=torch.uint8, device=dev)  # 2^(127-127)=1.0
    c_mx, e_mx = shortlist_rescore.shortlist_rescore(logits_s, x_s, w_mxfp8, sc_mxfp8, row_map, 16)
    ref_mx_e = torch.bmm(w_mxfp8[row_map[ref_f8_c]].float(), x_s.float().unsqueeze(-1)).squeeze(-1).topk(16, dim=-1).values
    assert torch.allclose(e_mx, ref_mx_e, atol=1e-3, rtol=1e-3)
    with pytest.raises(RuntimeError):
        shortlist_rescore.shortlist_rescore(logits_s, x_s, w_fp8[:512], None, None, 16)

    # 2. dsa_score_verify_tc kCoal128 (>=65536) AND !kCoal128 (<65536) with -1 padding slots
    for b, steps, ctx_len in [(4, 5, 16389), (2, 4, 2048)]:
        p_pages = 8192
        page_aux = torch.randint(0, 128, (p_pages, 132), dtype=torch.uint8, device=dev)
        page_aux[:, 128:].view(torch.float32).fill_(0.05)
        t_rows = b * steps
        q = torch.randn((t_rows, 4, 128), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
        w_sc = torch.randn((t_rows, 4), dtype=torch.float32, device=dev) * 0.2
        kv_indices = torch.randint(0, p_pages, (b * ctx_len,), dtype=torch.int32, device=dev)
        kv_indices[0] = -1  # exercise -1 slot guard in both kCoal128 and !kCoal128
        kv_indptr = torch.arange(0, (b + 1) * ctx_len, ctx_len, dtype=torch.int32, device=dev)
        row_seq = torch.arange(b, dtype=torch.int32, device=dev).repeat_interleave(steps)
        positions = torch.tensor([ctx_len - steps + s for _ in range(b) for s in range(steps)], dtype=torch.int64, device=dev)
        out_v = torch.full((t_rows, ctx_len), -999.0, dtype=torch.float32, device=dev)
        out_r = torch.full((t_rows, ctx_len), -999.0, dtype=torch.float32, device=dev)
        dsa_indexer.score_mqa(q, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, ctx_len, out=out_v, write_masked_inf=False, verify_steps=steps)
        dsa_indexer.score_mqa(q, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, ctx_len, out=out_r, write_masked_inf=True, verify_steps=1)
        for row in range(t_rows):
            vl = int(positions[row].item()) + 1
            assert torch.equal(out_v[row, :vl], out_r[row, :vl])

    # 3. nf12 out_fp32 + .cs streaming loads
    w_bf = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev) * 0.05
    wn = nf12.copy(w_bf)
    for m in (4, 16, 32):
        xm = torch.randn((m, 1024), dtype=torch.bfloat16, device=dev) * 0.1
        y_f32 = nf12.nf12_linear(xm, wn, splits=nf12.qkv_splits(512, 1024, xm.device), out_fp32=True)
        assert y_f32.dtype == torch.float32
        assert torch.allclose(y_f32, xm.float() @ w_bf.float().t(), atol=1e-2, rtol=1e-2)


def test_sparse_mqa_all_neg1_tile_and_w3_moe_grid_stride():
    from hibana.kernels import sparse_mqa, w3, w3_moe

    dev = "cuda"
    torch.manual_seed(4)
    # 1. sparse_mqa FP8 all-(-1) tile between valid tiles must not deadlock or corrupt output.
    n_pages, rows, topk = 256, 4, 192
    q = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device=dev) * 0.2
    kv_cache = torch.randint(0, 64, (n_pages, sparse_mqa.FP8_ROW_BYTES), dtype=torch.uint8, device=dev)
    kv_cache[:, 512:].view(torch.float32).fill_(0.05)
    topk_idx = torch.randint(0, n_pages, (rows, topk), dtype=torch.int32, device=dev)
    topk_idx[:, 64:128] = -1  # entire middle BN=64 tile is invalid (-1)
    out = sparse_mqa.sparse_mqa_decode_fp8(q, kv_cache, topk_indices=topk_idx, topk_kind="pages", splits=2)
    assert out.shape == q.shape and torch.isfinite(out).all()
    # Compare against compacted valid-only indices.
    valid_idx = torch.cat([topk_idx[:, :64], topk_idx[:, 128:]], dim=1)
    ref = sparse_mqa.sparse_mqa_decode_fp8(q, kv_cache, topk_indices=valid_idx, topk_kind="pages", splits=2)
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)

    # 2. w3_moe grid-strided execution when max_experts < active distinct experts (both MTMAX==1 and MTMAX>1).
    e, hidden, inter, topk_e = 16, 768, 4096, 10  # NemoChonkShape geometry
    levels = w3._codebook("lloyd")
    w1_raw = torch.randn((e * inter, hidden), dtype=torch.bfloat16, device=dev) * 0.05
    w2_raw = torch.randn((e * hidden, inter), dtype=torch.bfloat16, device=dev) * 0.05
    m1 = w3.pack_codes(*w3_moe.quantize(w1_raw, levels, ratios=(1.0,)), levels, rows_per_chunk=inter)
    m2 = w3.pack_codes(*w3_moe.quantize(w2_raw, levels, ratios=(1.0,)), levels, rows_per_chunk=hidden)
    experts = w3_moe.W3Experts.from_stacked(m1, m2, e)
    for m_rows in (4, 16, 24):
        x = torch.randn((m_rows, hidden), dtype=torch.bfloat16, device=dev) * 0.2
        ids = torch.stack([torch.randperm(e, device=dev)[:topk_e] for _ in range(m_rows)]).to(torch.int32)
        weights = torch.softmax(torch.randn((m_rows, topk_e), dtype=torch.float32, device=dev), dim=-1)
        ref_y = w3_moe.w3_moe(experts, x, ids, weights, max_experts=None)
        strided_y = w3_moe.w3_moe(experts, x, ids, weights, max_experts=3)
        assert torch.allclose(strided_y, ref_y, atol=1e-2, rtol=1e-2)


def test_shortlist_rescore_high_k_dynamic_smem_and_compact_conv_guard():
    from types import SimpleNamespace
    from hibana.kernels import gdp, shortlist_rescore

    dev = "cuda"
    # K=11776 puts dynamic smem (47,104 B) + static smem (~4.5 KiB) above the 48 KiB default limit.
    k_big, v_big, r = 11776, 512, 16
    logits = torch.randn((1, v_big), dtype=torch.bfloat16, device=dev)
    x = torch.randn((1, k_big), dtype=torch.bfloat16, device=dev) * 0.05
    weight = torch.randn((v_big, k_big), dtype=torch.bfloat16, device=dev) * 0.05
    assert shortlist_rescore.can_shortlist_rescore(logits, x, weight, None, None, r)
    cand, exact = shortlist_rescore.shortlist_rescore(logits, x, weight, None, None, r)
    ref_vals = (x.float() @ weight[cand[0]].float().t())[0]
    assert torch.allclose(exact[0], ref_vals, atol=5e-2, rtol=1e-2)

    # compact_conv must raise on mismatched layout instead of silently corrupting conv state.
    bad_pool = SimpleNamespace(
        layer_ids=[0],
        ssm_all=torch.zeros((1, 2, 4, 4, 4), dtype=torch.float32, device=dev),
        conv_all=torch.zeros((1, 2, 16, 4), dtype=torch.bfloat16, device=dev),
    )
    state = gdp.AcceptedState(bad_pool, batch=2, steps=4, key_heads=2, compact_conv=True)
    windows = torch.zeros((1, 2, 4, 16, 4), dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    counts = torch.tensor([2], dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="compact_conv"):
        state.commit_conv(bad_pool, windows, slots, counts)
