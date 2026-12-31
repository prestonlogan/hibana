"""GPU numerical & CUDA-graph tests for NemoChonk K6 (DSA Indexer) & K7 (Sparse MQA)."""

from __future__ import annotations

import pytest
import torch

from hibana.kernels import dsa_indexer
from hibana.kernels.dsa_indexer import (
    DEFAULT_AMAX_FLOOR, INDEX_HEAD_DIM, INDEX_HEADS, INDEX_NORM_EPS, INDEX_TOPK,
    PAGE_AUX_BYTES, WEIGHTS_SCALE, fused_k_norm_scatter, fused_q_quant_scale, layernorm, score_mqa, select_topk,
)
from hibana.kernels.sparse_mqa import (
    FP8_ROW_BYTES, HEAD_DIM, NUM_Q_HEADS, SM_SCALE, alloc_splitk_workspace,
    sparse_mqa_decode_bf16, sparse_mqa_decode_fp8, sparse_mqa_prefill_fp8,
    verify_splits, write_bf16_kv_cache, write_fp8_kv_cache,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _ref_quant_e4m3_ue8m0(x: torch.Tensor, amax_floor: float = 0.0):
    sc = (((x.float().abs().amax(dim=-1, keepdim=True).clamp_min(amax_floor) / 448.0).view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    return (x.float() * torch.where(sc == 0.0, 0.0, 1.0 / sc)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), sc.squeeze(-1)


def _ref_dsa_score_mqa(q_fp8, w_scaled, page_aux, kv_indices, kv_indptr, row_seq, positions, max_len):
    flat, out, qf = page_aux.reshape(-1, PAGE_AUX_BYTES), torch.full((q_fp8.shape[0], max_len), float("-inf"), dtype=torch.float32, device=q_fp8.device), q_fp8.float()
    for r in range(q_fp8.shape[0]):
        pos, s = int(positions[r]), int(row_seq[r])
        if pos < 0:
            continue
        ks, ke = int(kv_indptr[s]), int(kv_indptr[s + 1])
        n = min(ke - ks, pos + 1)
        if n > 0:
            pg = kv_indices[ks : ks + n].long()
            k_fp8, k_sc = flat[pg, :INDEX_HEAD_DIM].view(torch.float8_e4m3fn).float(), flat[pg, INDEX_HEAD_DIM:].view(torch.float32).squeeze(-1)
            out[r, :n] = (torch.einsum("hd,nd->hn", qf[r], k_fp8).clamp_min(0.0) * w_scaled[r].unsqueeze(-1)).sum(0) * k_sc
    return out


def _ref_mqa(q, k_rows, v_rows, *, kv_indices=None, kv_indptr=None, row_seq=None, positions=None, indices=None):
    out = torch.zeros_like(q, dtype=torch.float32)
    for r in range(q.shape[0]):
        if indices is not None:
            pg = indices[r][indices[r] >= 0].long()
        else:
            pos, s = int(positions[r]), int(row_seq[r])
            if pos < 0:
                continue
            ks, ke = int(kv_indptr[s]), int(kv_indptr[s + 1])
            pg = kv_indices[ks : ks + min(ke - ks, pos + 1)].long()
        if pg.numel() > 0:
            out[r] = torch.softmax((q[r].float() @ k_rows[pg].float().T) * SM_SCALE, dim=-1) @ v_rows[pg].float()
    return out


def _dequant_fp8_528(kv_cache):
    flat = kv_cache.reshape(-1, FP8_ROW_BYTES)
    sc = flat[:, 512:528].contiguous().view(torch.float32)
    k = torch.cat([flat[:, 0:128].view(torch.float8_e4m3fn).float() * sc[:, 0:1], flat[:, 128:256].view(torch.float8_e4m3fn).float() * sc[:, 1:2]], dim=-1)
    v = torch.cat([flat[:, 256:384].view(torch.float8_e4m3fn).float() * sc[:, 2:3], flat[:, 384:512].view(torch.float8_e4m3fn).float() * sc[:, 3:4]], dim=-1)
    return k, v


def _setup_k6(seq_lens, q_lens, page_size, seed):
    torch.manual_seed(seed)
    L_tot, T_q = sum(seq_lens), sum(q_lens)
    npg = max(4, (L_tot + 32 + page_size - 1) // page_size)
    page_aux = torch.zeros((npg, page_size, PAGE_AUX_BYTES), dtype=torch.uint8, device="cuda")
    fused_k_norm_scatter(torch.randn(npg * page_size, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 2.0,
                         torch.randn(INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16) + 1.0,
                         torch.randn(INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.2,
                         page_aux, torch.arange(npg * page_size, dtype=torch.int32, device="cuda"))
    kv_indices = torch.randperm(npg * page_size - 1, dtype=torch.int32, device="cuda")[:L_tot] + 1
    kv_indptr = torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))], dtype=torch.int32, device="cuda")
    row_seq = torch.cat([torch.full((ql,), i, dtype=torch.int32, device="cuda") for i, ql in enumerate(q_lens)])
    positions = torch.cat([torch.arange(sl - ql, sl, dtype=torch.int64, device="cuda") for sl, ql in zip(seq_lens, q_lens)])
    q_fp8, w_sc = fused_q_quant_scale(torch.randn(T_q, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 1.5,
                                      torch.randn(T_q, INDEX_HEADS, device="cuda", dtype=torch.bfloat16))
    return page_aux, kv_indices, kv_indptr, row_seq, positions, q_fp8, w_sc


def _setup_k7_kv(seq_lens, page_size, seed):
    torch.manual_seed(seed)
    L = sum(seq_lens)
    npg = max(4, (L + 8 + page_size - 1) // page_size)
    kv_cache = torch.zeros((npg, page_size, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    slots = torch.randperm(npg * page_size, device="cuda", dtype=torch.int32)[:L]
    write_fp8_kv_cache(torch.randn(L, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5,
                       torch.randn(L, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5, kv_cache, slots)
    kr, vr = _dequant_fp8_528(kv_cache)
    return kv_cache, kr, vr, slots, torch.tensor([0] + [sum(seq_lens[: i + 1]) for i in range(len(seq_lens))], dtype=torch.int32, device="cuda")


def test_k6_layernorm_and_q_quant_scale():
    torch.manual_seed(42)
    for T, D in ((1, 128), (17, 128), (64, 3072)):
        x, w, b = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 2.0, torch.randn(D, device="cuda", dtype=torch.bfloat16), torch.randn(D, device="cuda", dtype=torch.bfloat16)
        ref = torch.nn.functional.layer_norm(x.float(), (D,), w.float(), b.float(), INDEX_NORM_EPS).to(torch.bfloat16)
        assert (layernorm(x, w, b, eps=INDEX_NORM_EPS).float() - ref.float()).abs().max().item() <= 2e-2
    q, w = torch.randn(19, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 3.0, torch.randn(19, INDEX_HEADS, device="cuda", dtype=torch.bfloat16)
    q[3].zero_()
    q_fp8, w_sc = fused_q_quant_scale(q, w)
    ref_q, ref_q_sc = _ref_quant_e4m3_ue8m0(q, amax_floor=DEFAULT_AMAX_FLOOR)
    assert torch.equal(q_fp8.view(torch.uint8), ref_q.view(torch.uint8))
    torch.testing.assert_close(w_sc, w.float() * ref_q_sc * WEIGHTS_SCALE, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("page_size", [1, 64])
def test_k6_fused_k_norm_scatter(page_size):
    torch.manual_seed(100 + page_size)
    T, npg = 37, max(4, (40 + page_size - 1) // page_size)
    page_aux = torch.full((npg, page_size, PAGE_AUX_BYTES), 0xA5, dtype=torch.uint8, device="cuda")
    k_raw = torch.randn(T, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 2.5
    kw, kb = torch.randn(INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16), torch.randn(INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(npg * page_size, device="cuda", dtype=torch.int32)[:T]
    slots[3], slots[19] = -1, -1
    fused_k_norm_scatter(k_raw, kw, kb, page_aux, slots)
    ref_q, ref_s = _ref_quant_e4m3_ue8m0(torch.nn.functional.layer_norm(k_raw.float(), (INDEX_HEAD_DIM,), kw.float(), kb.float(), INDEX_NORM_EPS).bfloat16(), amax_floor=DEFAULT_AMAX_FLOOR)
    flat = page_aux.reshape(-1, PAGE_AUX_BYTES)
    for t in range(T):
        sl = int(slots[t])
        if sl >= 0:
            assert torch.equal(flat[sl, :INDEX_HEAD_DIM], ref_q[t].view(torch.uint8)) and flat[sl, INDEX_HEAD_DIM:].view(torch.float32).item() == pytest.approx(ref_s[t].item(), rel=1e-6)
    untouched = list(set(range(npg * page_size)) - set(slots[slots >= 0].tolist()))[:8]
    assert all(torch.all(flat[u] == 0xA5) for u in untouched)


@pytest.mark.parametrize("seq_lens,q_lens,page_size,topk", [
    ([128, 3000], [1, 1], 1, INDEX_TOPK), ([2048, 2049, 2500], [1, 1, 1], 64, INDEX_TOPK), ([1500, 2600], [32, 48], 64, INDEX_TOPK),
    ([1500, 2600], [32, 48], 64, 64), ([9000], [1], 1, INDEX_TOPK), ([2500, 9000], [2, 2], 1, INDEX_TOPK),
])
def test_k6_score_and_select_topk(seq_lens, q_lens, page_size, topk):
    page_aux, kv_indices, kv_indptr, row_seq, positions, q_fp8, w_sc = _setup_k6(seq_lens, q_lens, page_size, 200)
    max_len = max(seq_lens)
    scores = score_mqa(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, max_len)
    ref = _ref_dsa_score_mqa(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, max_len)
    valid = ref > float("-inf")
    assert torch.all(torch.isinf(scores[~valid]) & (scores[~valid] < 0)) and (scores[valid] - ref[valid]).abs().max().item() <= 1e-4
    pages_out = select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, topk=topk, max_len=max_len, output="pages")
    local_out = select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, topk=topk, max_len=max_len, output="local")
    for r in range(sum(q_lens)):
        s, pos = int(row_seq[r]), int(positions[r])
        ks, ke = int(kv_indptr[s]), int(kv_indptr[s + 1])
        nv = min(ke - ks, pos + 1)
        if nv <= topk:
            assert torch.equal(local_out[r, :nv], torch.arange(nv, dtype=torch.int32, device="cuda")) and torch.all(local_out[r, nv:] == -1)
        else:
            ref_vals = torch.topk(ref[r, :nv], topk, largest=True, sorted=True).values
            got_vals = ref[r, local_out[r].long()].sort(descending=True).values
            torch.testing.assert_close(got_vals, ref_vals, rtol=1e-4, atol=1e-3)
            assert local_out[r].unique().numel() == topk and torch.equal(pages_out[r], kv_indices[ks + local_out[r].long()])


@pytest.mark.parametrize("L", [1, 2047, 2048, 2049])
def test_k6_boundary_lengths_ties_and_extreme_scores(L: int):
    page_aux, kv_indices, kv_indptr, row_seq, positions, q_fp8, w_sc = _setup_k6([L], [1], 1, 404 + L)
    ref = _ref_dsa_score_mqa(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, L)
    assert (score_mqa(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, L) - ref).abs().max().item() <= 1e-4
    top_p = select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, topk=INDEX_TOPK, max_len=L, output="pages")
    if L <= INDEX_TOPK:
        assert torch.equal(top_p[0, :L], kv_indices[:L]) and torch.all(top_p[0, L:] == -1)
    else:
        assert torch.equal(top_p[0], kv_indices[torch.topk(ref[0], INDEX_TOPK, sorted=True).indices])
    if L == 2049:
        flat = page_aux.reshape(-1, PAGE_AUX_BYTES)
        flat[1 : L + 1, :INDEX_HEAD_DIM] = torch.ones((L, INDEX_HEAD_DIM), device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
        flat[1 : L + 1, INDEX_HEAD_DIM:].view(torch.float32).fill_(1.0)
        got = select_topk(torch.full((1, INDEX_HEADS, INDEX_HEAD_DIM), -1.0, device="cuda").to(torch.float8_e4m3fn),
                          torch.ones((1, INDEX_HEADS), dtype=torch.float32, device="cuda"), page_aux,
                          torch.arange(1, L + 1, dtype=torch.int32, device="cuda"), kv_indptr, row_seq, positions, topk=INDEX_TOPK, max_len=L, output="local")
        assert torch.equal(got[0], torch.arange(INDEX_TOPK, dtype=torch.int32, device="cuda"))
        flat[2049, INDEX_HEAD_DIM:].view(torch.float32).fill_(64.0)
        got_b = select_topk(torch.ones((1, INDEX_HEADS, INDEX_HEAD_DIM), device="cuda").to(torch.float8_e4m3fn),
                            torch.ones((1, INDEX_HEADS), dtype=torch.float32, device="cuda"), page_aux,
                            torch.arange(1, L + 1, dtype=torch.int32, device="cuda"), kv_indptr, row_seq, positions, topk=INDEX_TOPK, max_len=L, output="local")
        assert got_b[0, 0].item() == 2048 and len(set(got_b[0].tolist())) == INDEX_TOPK


def test_k6_cuda_graph_capture_and_replay():
    page_aux, kv_indices, kv_indptr, row_seq, positions, _, _ = _setup_k6([500, 3500, 2048, 1], [1, 1, 1, 1], 1, 505)
    pos_m = positions.clone()
    pos_m[3] = -1
    q_buf, w_buf = torch.randn(4, INDEX_HEADS, INDEX_HEAD_DIM, device="cuda", dtype=torch.bfloat16), torch.randn(4, INDEX_HEADS, device="cuda", dtype=torch.bfloat16)
    sc_buf, out_buf = torch.empty((4, 4096), dtype=torch.float32, device="cuda"), torch.empty((4, INDEX_TOPK), dtype=torch.int32, device="cuda")
    def body():
        qf, ws = fused_q_quant_scale(q_buf, w_buf)
        select_topk(qf, ws, page_aux, kv_indices, kv_indptr, row_seq, pos_m, topk=INDEX_TOPK, max_len=4096, output="pages", scores_scratch=sc_buf, out=out_buf)
    body()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    q_buf.normal_()
    w_buf.normal_()
    g.replay()
    assert (out_buf[0, :500] >= 1).all() and (out_buf[0, 500:] == -1).all() and (out_buf[1] >= 1).all() and (out_buf[3] == -1).all()


@pytest.mark.parametrize("page_size", [1, 64])
def test_k7_write_fp8_528(page_size):
    torch.manual_seed(606 + page_size)
    T, npg = 45, max(12, (61 + page_size - 1) // page_size)
    kv_cache = torch.zeros((npg, page_size, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    slots = torch.randperm(npg * page_size, device="cuda", dtype=torch.int32)[:T]
    slots[2], slots[18] = -1, -1
    k, v = torch.randn(T, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 3.0, torch.randn(T, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 2.0
    write_fp8_kv_cache(k, v, kv_cache, slots)
    valid = slots >= 0
    for got, src in zip(_dequant_fp8_528(kv_cache), (k, v)):
        ref_q, ref_s = _ref_quant_e4m3_ue8m0(src.view(T, 2, HEAD_DIM // 2))
        assert torch.equal(got[slots[valid].long()], (ref_q.float() * ref_s[..., None]).view(T, HEAD_DIM)[valid])
    written = torch.zeros(npg * page_size, dtype=torch.bool, device="cuda").index_fill_(0, slots[valid].long(), True)
    assert not kv_cache.reshape(-1, FP8_ROW_BYTES)[~written].any()


@pytest.mark.parametrize("seq_lens,rows_per_seq,page_size", [([128, 1900], 1, 1), ([64, 1500, 2048], 4, 64)])
def test_k7_fp8_decode_verify_dense_and_masked_tails(seq_lens, rows_per_seq, page_size):
    kv_cache, kr, vr, kv_indices, kv_indptr = _setup_k7_kv(seq_lens, page_size, 707 + page_size)
    q = torch.randn(len(seq_lens) * rows_per_seq, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 3.0
    rs = torch.arange(len(seq_lens), dtype=torch.int32, device="cuda").repeat_interleave(rows_per_seq)
    pos = torch.cat([torch.arange(sl - rows_per_seq, sl, dtype=torch.int64, device="cuda") for sl in seq_lens])
    out = sparse_mqa_decode_fp8(q, kv_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=rs, positions=pos, sm_scale=SM_SCALE)
    assert (out.float() - _ref_mqa(q, kr, vr, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=rs, positions=pos)).abs().max().item() <= 2e-2
    idx = torch.full((4, 32), -1, dtype=torch.int32, device="cuda")
    idx[0, :4], idx[2, :2] = kv_indices[0], kv_indices[:2]
    q4 = torch.randn(4, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    om = sparse_mqa_decode_fp8(q4, kv_cache, topk_indices=idx, topk_kind="pages", sm_scale=SM_SCALE)
    rm = _ref_mqa(q4, kr, vr, indices=idx)
    assert torch.all(om[1] == 0) and torch.all(om[3] == 0) and (om[[0, 2]].float() - rm[[0, 2]]).abs().max().item() <= 1.5e-2


@pytest.mark.parametrize("T,ctx_len,topk_w", [(1, 2500, 2048), (16, 4096, 2048)])
def test_k7_fp8_decode_verify_selecting_and_graph(T, ctx_len, topk_w):
    kv_cache, kr, vr, kv_indices, _ = _setup_k7_kv([ctx_len], 64, 808 + T)
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 2.5
    idx = torch.stack([kv_indices[torch.randperm(ctx_len, device="cuda")[:topk_w]] for _ in range(T)]).to(torch.int32)
    ws = alloc_splitk_workspace(T, verify_splits(T), device=kv_cache.device)
    out = sparse_mqa_decode_fp8(q, kv_cache, topk_indices=idx, topk_kind="pages", sm_scale=SM_SCALE, workspace=ws)
    assert (out.float() - _ref_mqa(q, kr, vr, indices=idx)).abs().max().item() <= 2e-2
    if T == 16:
        og = torch.empty_like(out)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sparse_mqa_decode_fp8(q, kv_cache, topk_indices=idx, topk_kind="pages", sm_scale=SM_SCALE, workspace=ws, out=og)
        g.replay()
        assert torch.equal(og, out)


@pytest.mark.parametrize("seq_lens,q_lens", [([64, 1500], [64, 128]), ([2050, 2600], [32, 48])])
def test_k7_fp8_prefill_dense_and_sparse_with_k6(seq_lens, q_lens):
    page_aux, kv_indices, kv_indptr, row_seq, positions, q_fp8, w_sc = _setup_k6(seq_lens, q_lens, 64, 1010)
    kv_cache = torch.zeros((page_aux.shape[0], 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    write_fp8_kv_cache(torch.randn(sum(seq_lens), 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5,
                       torch.randn(sum(seq_lens), 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5, kv_cache, kv_indices)
    kr, vr = _dequant_fp8_528(kv_cache)
    q = torch.randn(sum(q_lens), NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 2.0
    if max(seq_lens) <= 2048:
        assert (sparse_mqa_prefill_fp8(q, kv_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, positions=positions).float() -
                _ref_mqa(q, kr, vr, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, positions=positions)).abs().max().item() <= 2e-2
    else:
        for tk in ("local", "pages"):
            topk = select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, topk=INDEX_TOPK, output=tk)
            os_ = sparse_mqa_prefill_fp8(q, kv_cache, topk_indices=topk, topk_kind=tk, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq)
            ri = topk if tk == "pages" else torch.where(topk >= 0, kv_indices[kv_indptr[row_seq][:, None].long() + topk.clamp_min(0).long()], -1)
            assert (os_.float() - _ref_mqa(q, kr, vr, indices=ri)).abs().max().item() <= 2e-2


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("mode", ["dense", "selecting"])
def test_k7_mtp_bf16_sparse_mqa(page_size, mode):
    torch.manual_seed(1200 + page_size)
    sl = 160 if mode == "dense" else 2200
    npg = max(4, (sl + 8 + page_size - 1) // page_size)
    kp, vp = torch.zeros((npg, page_size, 1, HEAD_DIM), dtype=torch.bfloat16, device="cuda"), torch.zeros((npg, page_size, 1, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    slots = torch.randperm(npg * page_size, device="cuda", dtype=torch.int32)[:sl]
    write_bf16_kv_cache(torch.randn(sl, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5, torch.randn(sl, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5, kp, vp, slots)
    kf, vf, q = kp.reshape(-1, HEAD_DIM), vp.reshape(-1, HEAD_DIM), torch.randn(4, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 2.0
    if mode == "dense":
        ip, rs, pos = torch.tensor([0, sl], dtype=torch.int32, device="cuda"), torch.zeros(4, dtype=torch.int32, device="cuda"), torch.tensor([120, 121, 159, -1], dtype=torch.int64, device="cuda")
        out = sparse_mqa_decode_bf16(q, kp, vp, kv_indices=slots, kv_indptr=ip, row_seq=rs, positions=pos, sm_scale=SM_SCALE)
        assert torch.all(out[3] == 0) and (out[:3].float() - _ref_mqa(q, kf, vf, kv_indices=slots, kv_indptr=ip, row_seq=rs, positions=pos)[:3]).abs().max().item() <= 1e-2
    else:
        idx = torch.stack([slots[torch.randperm(sl, device="cuda")[:INDEX_TOPK]] for _ in range(4)]).to(torch.int32)
        idx[3] = -1
        out = sparse_mqa_decode_bf16(q, kp, vp, topk_indices=idx, topk_kind="pages", sm_scale=SM_SCALE)
        assert torch.all(out[3] == 0) and (out[:3].float() - _ref_mqa(q, kf, vf, indices=idx)[:3]).abs().max().item() <= 1e-2


def test_k6_k7_prefill_stride1_boundaries_and_cuda_graph():
    page_aux, kv_indices, kv_indptr, row_seq, positions, _, _ = _setup_k6([190, 95], [64, 48], 64, 1515)
    npg = page_aux.shape[0]
    kv_cache = torch.zeros((npg, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    k, v = torch.randn(285, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5, torch.randn(285, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5
    write_fp8_kv_cache(k, v, kv_cache, kv_indices)
    q_s1 = (torch.randn(112, 20, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.5)[:, :NUM_Q_HEADS, :]
    qo = torch.tensor([0, 64, 112], dtype=torch.int32, device="cuda")
    o_rs = sparse_mqa_prefill_fp8(q_s1, kv_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, row_seq=row_seq, positions=positions)
    o_qo = sparse_mqa_prefill_fp8(q_s1, kv_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, qo_indptr=qo, max_q_len=64, positions=positions)
    torch.testing.assert_close(o_rs, o_qo)
    o_cg = torch.empty_like(q_s1)
    sparse_mqa_prefill_fp8(q_s1, kv_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, qo_indptr=qo, max_q_len=64, positions=positions, out=o_cg)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sparse_mqa_prefill_fp8(q_s1, kv_cache, kv_indices=kv_indices, kv_indptr=kv_indptr, qo_indptr=qo, max_q_len=64, positions=positions, out=o_cg)
    g.replay()
    torch.testing.assert_close(o_cg, o_qo)


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("steps", [2, 5, 7])
def test_k6_score_mqa_verify_bitwise_and_graph(page_size, steps):
    seq_lens = [2200, 2350, 2100]
    q_lens = [steps] * len(seq_lens)
    page_aux, kv_indices, kv_indptr, row_seq, positions, q_fp8, w_sc = _setup_k6(seq_lens, q_lens, page_size, 1700 + steps + page_size)
    cap = 4096
    args = (q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions)
    ref = score_mqa(*args, cap, verify_steps=1)
    ver = score_mqa(*args, cap, verify_steps=steps)
    assert torch.equal(ref, ver)

    # A full group starting one row late spans two different KV tables.
    shifted = score_mqa(*args, cap, row_offset=1, chunk_rows=steps, verify_steps=steps)
    assert torch.equal(shifted, ref[1:1 + steps])
    with pytest.raises(RuntimeError, match="row_offset"):
        dsa_indexer._module().score_mqa_verify(*args, shifted, 1, steps, cap, steps)
    assert torch.equal(score_mqa(*args, cap, row_offset=steps, verify_steps=steps), ref[steps:])

    # Scratch has room for two whole sequences and one extra row.
    scratch = torch.empty((steps * 2 + 1, cap), dtype=torch.float32, device="cuda")
    tk_ref = select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, max_len=cap, verify_steps=1)
    tk_ver = select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, max_len=cap, scores_scratch=scratch, verify_steps=steps)
    assert torch.equal(tk_ref, tk_ver)

    out_cg = torch.empty_like(tk_ver)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        select_topk(q_fp8, w_sc, page_aux, kv_indices, kv_indptr, row_seq, positions, max_len=cap, scores_scratch=scratch, out=out_cg, verify_steps=steps)
    g.replay()
    assert torch.equal(out_cg, tk_ref)

    if page_size == 1 and steps == 2:
        with pytest.raises(ValueError, match="max_len"):
            score_mqa(*args, -1, out=ref, verify_steps=steps)
        bad_aux = torch.zeros((page_aux.shape[0], 133), dtype=torch.uint8, device="cuda")[:, 1:]
        with pytest.raises(RuntimeError, match="4-byte aligned"):
            score_mqa(q_fp8, w_sc, bad_aux, kv_indices, kv_indptr, row_seq, positions, cap, verify_steps=steps)
