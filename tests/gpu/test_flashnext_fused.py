"""Fused Flash-Next kernels against their torch definitions (hibana/model/flashnext math)."""
import functools

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hibana.kernels import flashnext_fused as fk  # noqa: E402

H, HC = 2560, 4


def _close(a, b, tol=2e-2):
    a, b = a.float(), b.float()
    assert a.shape == b.shape
    err = (a - b).abs().max().item()
    ref = b.abs().max().item() + 1e-6
    assert err <= tol * ref + 1e-3, (err, ref)


@pytest.mark.parametrize("t", [1, 4, 37])
def test_grouped_norm(t):
    x = torch.randn(t, HC * H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(HC * H, device="cuda", dtype=torch.bfloat16) * 0.5
    xf = x.float().reshape(t, HC, H)
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2) * (1 + w.float())
    _close(fk.grouped_gemma_rms(x, w, 1e-6, H), ref.to(torch.bfloat16))


@pytest.mark.parametrize("t", [1, 4])
def test_gate_mean_and_inject(t):
    u = torch.randn(t, HC * H, device="cuda", dtype=torch.bfloat16) * 3
    n = torch.randn(t, HC * H, device="cuda", dtype=torch.bfloat16)
    ref = (torch.sigmoid(u.float()).view(t, HC, H) * n.float().view(t, HC, H)).mean(-2)
    _close(fk.gate_mean(u, n, HC, H), ref.to(torch.bfloat16))
    hyper = torch.randn(t, HC * H, device="cuda", dtype=torch.bfloat16)
    block = torch.randn(t, H, device="cuda", dtype=torch.bfloat16)
    inj = torch.randn(t, HC, device="cuda", dtype=torch.bfloat16)
    ref = (hyper.float().view(t, HC, H) + block.float().unsqueeze(1) * 2 * torch.sigmoid(inj.float()).unsqueeze(-1)).flatten(-2)
    _close(fk.inject_combine(hyper, block, inj, HC, H), ref.to(torch.bfloat16))


@pytest.mark.parametrize("keep_fp8", [False, True])
@pytest.mark.parametrize("rows", [1, 4, 8, 10, 16, 17, 64])
@pytest.mark.parametrize("n,k", [(2048, 512), (4096, 2048), (1024, 2560)])
def test_nvfp4_trunk_matches_bf16_reference(rows, n, k, keep_fp8):
    """The packed kernel (up to 16 rows), and flashinfer's GEMM or the kept FP8 copy past it, against the BF16 product."""
    from hibana.model.flashnext.linear import TrunkLinear

    g = torch.Generator(device="cuda").manual_seed(rows * 31 + n + k)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    lin = TrunkLinear.from_bf16(w, "nvfp4", keep_fp8=keep_fp8)
    assert lin.nvfp4 is not None and (lin.scale is not None) == keep_fp8
    cos = F.cosine_similarity(lin(x).float().flatten(), (x.float() @ w.float().T).flatten(), dim=0).item()
    assert cos > (0.994 if rows <= 16 or keep_fp8 else 0.985), cos


@pytest.mark.parametrize("shape", [(1, 2560), (4, 6144), (3, 640)])
def test_quant_small_matches_draft_quant(shape):
    from hibana.kernels.draft_fp8 import quant_dynamic
    x = (torch.randn(shape, device="cuda") * 4).to(torch.bfloat16).contiguous()
    wscale = torch.tensor([[0.0123]], device="cuda")
    q, scale, alpha = fk.quant_fp8_small(x, wscale)
    q2, scale2 = quant_dynamic(x)
    assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8)) and torch.allclose(scale, scale2)
    assert torch.allclose(alpha, (scale2 * wscale).reshape(1))


@pytest.mark.parametrize("m", [1, 4, 16])
def test_route_topk(m):
    logits = (torch.randn(m, 512, device="cuda") * 2).to(torch.bfloat16)
    ids, w = fk.route_topk(logits, 10)
    probs = torch.softmax(logits.float(), -1)
    rw, ri = probs.topk(10, -1)
    # ties among BF16 logits may be ordered differently: compare as sets and the weight mass
    assert torch.equal(ids.long().sort(-1).values, ri.sort(-1).values)
    _close(w.sort(-1, descending=True).values, (rw / rw.sum(-1, keepdim=True)).sort(-1, descending=True).values, 1e-4)


@pytest.mark.parametrize("steps", [1, 5])
@pytest.mark.parametrize("repeat", [False, True])
def test_route_topk_padded_rows(steps, repeat):
    """A graph's padded requests (dummy slot 0) read no extra experts: E at weight 0, or row 0's top 1 with `repeat`;
    the real rows' ids and weights are the same bits as without slots."""
    slots = torch.tensor([3, 7, 1, 0], dtype=torch.int32, device="cuda")
    logits = (torch.randn(4 * steps, 512, device="cuda") * 2).to(torch.bfloat16)
    ids0, w0 = fk.route_topk(logits, 10)
    ids, w = fk.route_topk(logits, 10, slots, steps, repeat=repeat)
    real = 3 * steps
    assert torch.equal(ids[:real], ids0[:real]) and torch.equal(w[:real], w0[:real])
    assert torch.equal(ids[real:], torch.full_like(ids[real:], int(ids0[0, 0]) if repeat else 512))
    assert torch.equal(w[real:], torch.zeros_like(w[real:]))


def test_moe_combine_silu_mul_sigmoid_gate():
    t = 4
    routed = torch.randn(t, H, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn(t, H, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(t, H, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(H, device="cuda") * 0.01
    ref = routed.float() + torch.sigmoid(x.float() @ g) [:, None] * shared.float()
    _close(fk.moe_combine(routed, shared, x, g), ref.to(torch.bfloat16))
    gu = torch.randn(t, 1280, device="cuda", dtype=torch.bfloat16)
    _close(fk.silu_mul(gu), (F.silu(gu[:, :640].float()) * gu[:, 640:].float()).to(torch.bfloat16))
    qkv = torch.randn(t, 24 * 512 + 2 * 512, device="cuda", dtype=torch.bfloat16)
    gate = qkv[:, : 24 * 512].view(t, 24, 512)[..., 256:]
    attn = torch.randn(t, 24, 256, device="cuda", dtype=torch.bfloat16)
    ref = (attn.float() * torch.sigmoid(gate.float())).reshape(t, -1)
    _close(fk.sigmoid_gate(attn, gate), ref.to(torch.bfloat16))


@pytest.mark.parametrize("r", [1, 10, 40])
def test_expert_gemv(r):
    e, n, k = 16, 1280, 2560
    w = (torch.randn(e, n, k, device="cuda") * 0.02)
    scale = (w.abs().amax(dim=(1, 2)) / 448).clamp_min(1e-12)
    w8 = (w / scale[:, None, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    x = torch.randn(r, k, device="cuda", dtype=torch.bfloat16)
    idx = torch.randint(0, e, (r,), device="cuda", dtype=torch.int32)
    ref = torch.stack([(w8[i].float() * scale[i]) @ x[j].float() for j, i in enumerate(idx.tolist())])
    _close(fk.expert_gemv(w8, scale, x, idx), ref.to(torch.bfloat16), 1e-2)


@pytest.mark.parametrize("shape", [(1, 320, 10240), (4, 10240, 320), (2, 2560, 640)])
def test_fp8_gemv_any(shape):
    m, n, k = shape
    w = (torch.randn(n, k, device="cuda") * 0.02)
    ws = (w.abs().amax() / 448).reshape(1, 1)
    w8 = (w / ws).to(torch.float8_e4m3fn)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale, alpha = fk.quant_fp8_small(x.contiguous(), ws)
    ref = (q.float() @ w8.float().T) * alpha
    _close(fk.fp8_gemv_any(q, w8, alpha), ref.to(torch.bfloat16), 1e-2)


# ---- draft-step fusions: bitwise against the unfused chains they replace ----

def _act_input(m, k, seed, outliers=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g) * 3
    if outliers:
        x[:, :: max(1, k // 7)] *= 40  # a few loud channels set the per-tensor scale
    return x.to(torch.bfloat16).contiguous()


def _fp8_weight(n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g) * 0.02
    ws = (w.abs().amax() / 448).reshape(1, 1)
    return (w / ws).to(torch.float8_e4m3fn), ws


def _bits(t):
    t = t.contiguous()
    return t.view(torch.uint8) if t.element_size() == 1 else t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("n,k", [(13312, 2560), (2560, 6144), (2560, 2560), (1280, 2560), (2560, 8192)])
def test_fp8_gemv_quant_cuda_bitwise(m, n, k):
    from hibana.kernels.fp8_gemv_cuda import fp8_gemv_cuda, fp8_gemv_quant_cuda
    w8, ws = _fp8_weight(n, k, 1)
    for seed in range(3):
        x = _act_input(m, k, seed, outliers=seed != 0)
        q, scale, alpha = fk.quant_fp8_small(x, ws)
        ref = fp8_gemv_cuda(q, w8, alpha)
        got_scale = torch.empty(1, device="cuda")
        got = fp8_gemv_quant_cuda(x, w8, ws, got_scale)
        assert torch.equal(_bits(got), _bits(ref)) and torch.equal(got_scale, scale.reshape(1))


def test_fp8_gemv_quant_cuda_zero_and_tiny():
    from hibana.kernels.fp8_gemv_cuda import fp8_gemv_cuda, fp8_gemv_quant_cuda
    w8, ws = _fp8_weight(2560, 2560, 2)
    for x in (torch.zeros(2, 2560, device="cuda", dtype=torch.bfloat16), (torch.randn(2, 2560, device="cuda") * 1e-30).to(torch.bfloat16)):
        q, _, alpha = fk.quant_fp8_small(x, ws)
        assert torch.equal(_bits(fp8_gemv_quant_cuda(x, w8, ws)), _bits(fp8_gemv_cuda(q, w8, alpha)))


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("n,k,act", [(320, 10240, fk.ACT_NONE), (10240, 320, fk.ACT_NONE), (10240, 320, fk.ACT_SILU), (2560, 640, fk.ACT_SILU_MUL),
                                     (2560, 640, fk.ACT_NONE)])
def test_fp8_gemv_quant_any_bitwise(m, n, k, act):
    w8, ws = _fp8_weight(n, k, 3)
    for seed in range(3):
        x = _act_input(m, 2 * k if act == fk.ACT_SILU_MUL else k, seed, outliers=seed != 0)
        a = F.silu(x) if act == fk.ACT_SILU else fk.silu_mul(x) if act == fk.ACT_SILU_MUL else x
        q, scale, alpha = fk.quant_fp8_small(a.contiguous(), ws)
        ref = fk.fp8_gemv_any(q, w8, alpha)
        got_scale = torch.empty(1, device="cuda")
        got = fk.fp8_gemv_quant_any(x, w8, ws, act, scale_out=got_scale)
        assert torch.equal(_bits(got), _bits(ref)) and torch.equal(got_scale, scale.reshape(1))


@triton.jit
def _silu_probe(X, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < N, other=0.0).to(tl.float32)
    tl.store(Y + i, fk._silu_torch(x).to(tl.bfloat16), mask=i < N)


def test_silu_matches_torch_on_every_bf16():
    """The fused kernels' SiLU (ACT_SILU) equals F.silu on every BF16 value."""
    x = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)
    y = torch.empty_like(x)
    _silu_probe[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
    ref = F.silu(x)
    finite = torch.isfinite(ref)
    assert torch.equal(_bits(y[finite]), _bits(ref[finite]))


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("act", [fk.ACT_NONE, fk.ACT_SILU_MUL])
def test_expert_gemv_fused_bitwise(m, act):
    e, topk, h, inter = 32, 10, 2560, 640
    g = torch.Generator(device="cuda").manual_seed(5)
    n, k = (h, inter) if act == fk.ACT_SILU_MUL else (2 * inter, h)
    w = torch.randn(e, n, k, device="cuda", generator=g) * 0.02
    scale = (w.abs().amax(dim=(1, 2)) / 448).clamp_min(1e-12)
    w8 = (w / scale[:, None, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    idx = torch.randint(0, e, (m * topk,), device="cuda", generator=g, dtype=torch.int32)
    if act == fk.ACT_SILU_MUL:
        x = _act_input(m * topk, 2 * inter, 6)
        ref = fk.expert_gemv(w8, scale, fk.silu_mul(x), idx)
        got = fk.expert_gemv_fused(w8, scale, x, idx, act=act)
    else:
        x = _act_input(m, h, 6)
        ref = fk.expert_gemv(w8, scale, x.repeat_interleave(topk, 0), idx)
        got = fk.expert_gemv_fused(w8, scale, x, idx, x_div=topk)
    assert torch.equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("t", [1, 4])
def test_qkv_epilogue_bitwise(t):
    from hibana.kernels.qk_norm_rope import qk_norm_rope
    from hibana.model.rope import PartialRotary
    hq, hkv, d, rot = 24, 2, 256, 64
    rope = PartialRotary(d, rot, 10_000_000.0, 4096, torch.device("cuda"))
    qkv = _act_input(t, hq * 2 * d + 2 * hkv * d, 7)
    pos = torch.tensor([3, 700, 1500, 4000][:t], device="cuda")
    qw = torch.randn(d, device="cuda").to(torch.bfloat16) * 0.1
    kw = torch.randn(d, device="cuda").to(torch.bfloat16) * 0.1
    pages = torch.tensor([9, 2, 31, 17][:t], device="cuda", dtype=torch.int32)
    k_ref = torch.zeros(40, 1, hkv, d, device="cuda", dtype=torch.bfloat16)
    v_ref, k_got, v_got = torch.zeros_like(k_ref), torch.zeros_like(k_ref), torch.zeros_like(k_ref)
    q, k = qk_norm_rope(qkv, pos, rope.cos_sin, qw, kw, hq, hkv, d, rot, 1e-6)
    v = qkv[:, hq * 2 * d + hkv * d:].view(t, hkv, d).contiguous()
    k_ref[pages, 0] = k
    v_ref[pages, 0] = v
    q_got = fk.qkv_epilogue(qkv, pos, rope.cos_sin, qw, kw, k_got, v_got, pages, hq, hkv, d, rot, 1e-6)
    assert torch.equal(_bits(q_got), _bits(q)) and torch.equal(_bits(k_got), _bits(k_ref)) and torch.equal(_bits(v_got), _bits(v_ref))


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_moe_combine_routed_bitwise(m):
    """Bits over 4M+ outputs: a contracted product (an FMA) flips the BF16 rounding of only a few in a million."""
    topk, h = 10, 2560
    g = torch.Generator(device="cuda").manual_seed(8)
    for _ in range(max(1, 1600 // m)):
        y = (torch.randn(m * topk, h, device="cuda", generator=g) * 3).to(torch.bfloat16)
        w = torch.rand(m, topk, device="cuda", generator=g)
        w = w / w.sum(-1, keepdim=True)
        shared = torch.randn(m, h, device="cuda", generator=g).to(torch.bfloat16)
        x = torch.randn(m, h, device="cuda", generator=g).to(torch.bfloat16)
        gate = torch.randn(h, device="cuda", generator=g) * 0.01
        routed = (y.float() * w.reshape(-1)[:, None]).view(m, topk, -1).sum(1).to(torch.bfloat16)
        ref = fk.moe_combine(routed, shared, x, gate)
        assert torch.equal(_bits(fk.moe_combine_routed(y, w, shared, x, gate)), _bits(ref))


@pytest.mark.parametrize("t", [1, 4, 5, 20])
def test_grouped_norm_amax_and_parallel_quant_bitwise(t):
    x = _act_input(t, HC * H, 9)
    w = (torch.randn(HC * H, device="cuda") * 0.5).to(torch.bfloat16)
    ref = fk.grouped_gemma_rms(x, w, 1e-6, H)
    y, parts = fk.grouped_gemma_rms(x, w, 1e-6, H, amax=True)
    assert torch.equal(_bits(y), _bits(ref)) and parts.shape == (t * HC,)
    assert torch.equal(parts.max(), y.float().abs().max())
    ws = torch.tensor([[0.0123]], device="cuda")
    q, scale, _ = fk.quant_fp8_small(y, ws)
    q2, scale2 = fk.quant_fp8_parts(y, parts)
    assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8)) and torch.equal(scale, scale2)


@pytest.mark.parametrize("t", [1, 5, 300, 4096])
@pytest.mark.parametrize("scale", [0.05, 1.0, 400.0])
def test_inject_combine_norm_bitwise(t, scale):
    """The combine and the next hyper-connection's norm in one pass: the two kernels' bits, maxima included."""
    hyper = (torch.randn(t, HC * H, device="cuda") * scale).to(torch.bfloat16)
    block = (torch.randn(t, H, device="cuda") * scale).to(torch.bfloat16)
    inj = torch.randn(t, HC, device="cuda").to(torch.bfloat16)
    w = (torch.randn(HC * H, device="cuda") * 0.5).to(torch.bfloat16)
    y_ref = fk.inject_combine(hyper, block, inj, HC, H)
    n_ref, parts_ref = fk.grouped_gemma_rms(y_ref, w, 1e-6, H, amax=True)
    y, n, parts = fk.inject_combine_norm(hyper, block, inj, HC, H, w, 1e-6)
    assert torch.equal(_bits(y), _bits(y_ref)) and torch.equal(_bits(n), _bits(n_ref)) and torch.equal(parts, parts_ref)


def _inject_operands(t: int, kind: int, seed: int):
    """Inject GEMV operands [t, HC*H] x [HC, HC*H]: plain, cancelling inside every 256 / 448 block (the per-split FP32
    partials' low bits reach the BF16 output), wide per-16 scales, or one huge cancelling pair among small values
    per split chunk (the split sum's order decides)."""
    k = HC * H
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(t, k, device="cuda", generator=g)
    w = torch.randn(HC, k, device="cuda", generator=g) * 0.02
    if kind in (1, 2):
        blk = 256 if kind == 1 else 448
        n = k // blk * blk
        xb, wb = x[:, :n].view(t, -1, blk), w[:, :n].view(HC, -1, blk)
        xb[..., blk // 2:] = xb[..., :blk // 2].flip(-1)
        wb[..., blk // 2:] = -wb[..., :blk // 2].flip(-1)
        x[:, torch.randint(0, k, (16,), device="cuda", generator=g)] *= 1.01
    elif kind == 3:
        x = x * torch.exp2(torch.randint(-20, 20, (k // 16,), device="cuda", generator=g).float()).repeat_interleave(16)
    elif kind == 4:
        x, w = torch.zeros_like(x), torch.zeros_like(w)
        for step in (256, 448):
            idx = torch.arange(0, k, step, device="cuda")
            vals = torch.randint(1, 64, (t, idx.numel()), device="cuda", generator=g).float()
            vals[:, :2] = torch.tensor([2.0 ** 30, -(2.0 ** 30)], device="cuda")
            x[:, idx] = vals[:, torch.randperm(idx.numel(), device="cuda", generator=g)]
            w[:, idx] = 1.0
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


@pytest.mark.parametrize("t", list(range(1, 36)) + [64, 123])
def test_inject_logits_are_cublas(t):
    """The inject GEMV inside `inject_combine_norm` is cuBLAS's BF16 x @ W^T bitwise at every row count it covers
    (`inject_splits`); the rows it leaves to cuBLAS stay there."""
    if fk.inject_splits(t, HC * H, torch.device("cuda")) is None:
        assert t == 1 or t > 32 or torch.cuda.get_device_capability() != (12, 1)
        return
    for kind in range(5):
        for seed in range(3):
            x, w = _inject_operands(t, kind, seed * 7 + t)
            assert torch.equal(_bits(fk.inject_logits(x, w)), _bits(x @ w.T)), (kind, seed)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                   reason="the split-K inject GEMV reproduces GB10's cuBLAS: GB10 only")
@pytest.mark.parametrize("t", [2, 5, 8, 16, 17, 28, 32])
def test_inject_combine_norm_with_the_gemv_bitwise(t):
    """`inject_combine_norm` given (x, W) is the call given cuBLAS's x @ W^T, outputs and maxima, also captured."""
    hyper = torch.randn(t, HC * H, device="cuda").to(torch.bfloat16)
    block = torch.randn(t, H, device="cuda").to(torch.bfloat16)
    w = (torch.randn(HC * H, device="cuda") * 0.5).to(torch.bfloat16)
    for kind in range(5):
        x, wi = _inject_operands(t, kind, t)
        want = fk.inject_combine_norm(hyper, block, x @ wi.T, HC, H, w, 1e-6)
        got = fk.inject_combine_norm(hyper, block, (x, wi), HC, H, w, 1e-6)
        for a, b in zip(got, want):
            assert torch.equal(_bits(a) if a.dtype == torch.bfloat16 else a, _bits(b) if b.dtype == torch.bfloat16 else b), kind
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fk.inject_combine_norm(hyper, block, (x, wi), HC, H, w, 1e-6)
    x.copy_(torch.randn_like(x)); hyper.copy_(torch.randn_like(hyper))
    g.replay()
    want = fk.inject_combine_norm(hyper, block, x @ wi.T, HC, H, w, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(out, want))


@pytest.mark.parametrize("w8a16", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 4, 5, 16, 24, 25])
@pytest.mark.parametrize("shape,act", [((320, 10240), fk.ACT_NONE), ((10240, 320), fk.ACT_SILU), ((2560, 640), fk.ACT_SILU_MUL), ((13312, 2560), fk.ACT_NONE),
                                       ((2560, 2560), fk.ACT_SILU), ((256, 8192), fk.ACT_NONE), ((8192, 256), fk.ACT_SILU),
                                       ((2048, 512), fk.ACT_SILU_MUL)])
def test_trunk_linear_fused_paths_bitwise(w8a16, rows, shape, act):
    """TrunkLinear's fused FP8 calls equal the unfused chain they replaced: act, quantize, then GEMV or cuBLAS; with
    `w8a16`, act and then `gemv` or `qkv` on the BF16 input for the calls those take."""
    from hibana.kernels import inkling
    from hibana.kernels.fp8_gemv_cuda import fp8_gemv_cuda
    from hibana.model.flashnext.linear import TrunkLinear
    n, k = shape
    lin = TrunkLinear.from_bf16((torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16), "fp8")
    lin.w8a16 = w8a16
    x = _act_input(rows, 2 * k if act == fk.ACT_SILU_MUL else k, 10)
    a = F.silu(x) if act == fk.ACT_SILU else fk.silu_mul(x) if act == fk.ACT_SILU_MUL else x
    a = a.contiguous()
    if w8a16 and rows <= inkling.GEMV_ROWS:
        ref = inkling.gemv(a, lin.weight, scales=lin.scale.reshape(1))
    elif w8a16 and rows <= inkling.QKV_ROWS and k % 256 == 0:
        ref = inkling.qkv(a, lin.weight, scales=lin.scale.reshape(1), splits=inkling.qkv_splits(n, k))
    else:
        if a.numel() <= 65536:
            q, scale, alpha = fk.quant_fp8_small(a, lin.scale)
        else:
            from hibana.kernels.draft_fp8 import quant_dynamic
            q, scale = quant_dynamic(a)
            alpha = (scale * lin.scale).reshape(1)
        if rows <= 4 and k % 512 == 0 and k <= 8192:
            ref = fp8_gemv_cuda(q, lin.weight, alpha)
        elif rows <= 4:
            ref = fk.fp8_gemv_any(q, lin.weight, alpha)
        else:
            ref = torch._scaled_mm(q, lin.weight.T, scale_a=scale, scale_b=lin.scale, out_dtype=torch.bfloat16)
    assert torch.equal(_bits(lin(x, act=act)), _bits(ref))
    if act == fk.ACT_NONE and k == HC * H:  # with the producer's block maxima
        parts = a.float().abs().view(rows * HC, H).amax(-1)
        assert torch.equal(_bits(lin(x, amax_parts=parts)), _bits(ref))


@pytest.mark.parametrize("m", [1, 5, 20, 64])
@pytest.mark.parametrize("inter", [640, 320])
def test_silu_mul_quant_groups_bitwise(m, inter):
    from hibana.kernels import w3
    for seed in range(4):
        gu = _act_input(m, 2 * inter, seed, outliers=seed % 2 == 1)
        if seed == 3:
            gu[:, :64] = 0  # all-zero groups take the 1e-12 scale floor
            gu[:, 64:96] = (torch.randn(m, 32, device="cuda") * 1e-20).to(torch.bfloat16)
        q, s = w3.quant_groups(fk.silu_mul(gu))
        q2, s2 = fk.silu_mul_quant_groups(gu)
        assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8)) and torch.equal(s, s2)


@pytest.mark.parametrize("m", [1, 16, 64, 128])
def test_silu_mul_quant_groups_pairs_torch_chain_bitwise(m):
    """The 27B MLP's 3-bit decode input: gate/up interleaved in blocks of 64, the product rounded as ops.silu_and_mul."""
    from hibana.kernels import ops, w3
    for seed in range(3):
        gu = _act_input(m, 2 * 17408, seed, outliers=seed % 2 == 1)
        q, s = w3.quant_groups(ops.silu_and_mul(gu, 64))
        q2, s2 = fk.silu_mul_quant_groups(gu, 64, torch_chain=True)
        assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8)) and torch.equal(s, s2)


# ---- the NVFP4 routed experts (MoeLayer): every decode/verify path against the CUTLASS chain at the default tactic ----

class _Snapshot:
    """The two SnapshotWeights calls MoeLayer makes, from a dict."""
    def __init__(self, t):
        self.t = t

    def get(self, name):
        return self.t[name]

    def get_whole(self, names, device):
        return {n: self.t[n] for n in names}


@functools.lru_cache(maxsize=4)
def _moe_layer(name: str, tp: int = 1):
    """A Qwen4 or Flash-Next MoE layer through its constructor: random NVFP4 codes, block scales over several octaves
    (FP32 sums round), global and input scales at the checkpoint's magnitudes (activations and the intermediate fill the
    E4M3 block scales' range), FP8 shared expert, the fast profile's expert sharing."""
    from hibana.model.flashnext.linear import TrunkLinear
    from hibana.model.flashnext.moe import MoeLayer
    from hibana.target import TARGETS
    target = TARGETS[name].shard(tp) if tp > 1 else TARGETS[name]
    e, h, i = target.num_experts, target.hidden_size, target.moe_intermediate_size
    g = torch.Generator(device="cuda").manual_seed(4)
    p = "mlp"
    scale2 = [(torch.rand(e, device="cuda", generator=g) + 0.5) * 7e-3 for _ in range(2)]  # gate and up share one
    t = {f"{p}.gate.weight": (torch.randn(e, h, device="cuda", generator=g) * 0.03).bfloat16(),
         f"{p}.shared_expert_gate.weight": (torch.randn(1, h, device="cuda", generator=g) * 0.02).bfloat16()}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        n, k = (h, i) if proj == "down_proj" else (i, h)
        t[f"{p}.shared_expert.{proj}.weight"] = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
        codes = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda", generator=g)
        scales = torch.exp2(torch.randn(e, n, k // 16, device="cuda", generator=g) * 1.5).to(torch.float8_e4m3fn)
        for j in range(e):
            t.update({f"{p}.experts.{j}.{proj}.weight": codes[j], f"{p}.experts.{j}.{proj}.weight_scale": scales[j],
                      f"{p}.experts.{j}.{proj}.weight_scale_2": scale2[proj == "down_proj"][j],
                      f"{p}.experts.{j}.{proj}.input_scale": torch.tensor(1e-3 if proj == "down_proj" else 1e-2, device="cuda")})
    layer = MoeLayer(_Snapshot(t), p, torch.device("cuda:0"), target, TrunkLinear, "fp8")
    layer.shared_gate_up.w8a16 = layer.shared_down.w8a16 = True
    layer.keep, layer.budget, layer.per_request = 4, 64, 24
    return layer


def _moe_call(layer, rows: int, slots: list[int], seed: int):
    """x [rows, H] (each request's rows correlated, as a draft's are; channels over several octaves) and the forward
    context of `slots` requests."""
    from types import SimpleNamespace
    g = torch.Generator(device="cuda").manual_seed(seed)
    reqs, steps, hidden = len(slots), rows // len(slots), layer.hidden
    x = (torch.randn(reqs, 1, hidden, device="cuda", generator=g)
         + 0.7 * torch.randn(reqs, steps, hidden, device="cuda", generator=g))
    x = x * torch.exp2(torch.randn(hidden, device="cuda", generator=g) * 1.5)
    s = torch.tensor(slots, dtype=torch.int32, device="cuda")
    ctx = (SimpleNamespace(mode="decode", slots=s, routing=None) if steps == 1 else
           SimpleNamespace(mode="verify", seq_slots=s, verify_steps=steps, routing=None))
    return x.reshape(rows, hidden).bfloat16().contiguous(), ctx


def _cutlass(layer, x, ids, w):
    from flashinfer.fused_moe import cutlass_fused_moe
    out = cutlass_fused_moe(input=x, token_selected_experts=ids, token_final_scales=w, fc1_expert_weights=layer.w13_long,
                            fc2_expert_weights=layer.w2_long, output_dtype=torch.bfloat16, quant_scales=layer.quant_scales,
                            use_fused_finalize=False, tune_max_num_tokens=max(1, 1 << (x.shape[0] - 1).bit_length()))
    return out[0] if isinstance(out, (list, tuple)) else out


def _cutlass_pairs(layer, x, ids):
    """CUTLASS's output of each pair alone, for the pairs that name an expert: x's row once per pair at weight 1, so the
    finalize's one product is exact. Returns the mask of those pairs (flattened ids) and their outputs."""
    k = ids.shape[1]
    flat = ids.reshape(-1)
    named = (flat >= 0) & (flat < layer.experts)
    q = named.nonzero().flatten()
    pair_ids = flat[q].reshape(-1, 1).contiguous()
    return named, _cutlass(layer, x[q // k].contiguous(), pair_ids, torch.ones(pair_ids.shape, device="cuda"))


def _nvfp4_moe(layer, x, ids, max_experts):
    from hibana.kernels import nvfp4_moe
    return nvfp4_moe.moe(x, ids, layer.w13, layer.s13, layer.w2, layer.s2, layer.g1, layer.g2, layer.a13, layer.a2,
                         max_experts)


@pytest.mark.parametrize("name", ["qwen4", "flashnext"])
@pytest.mark.parametrize("m", [1, 3, 10, 40])
def test_nvfp4_moe_tactics_bitwise(name, m, monkeypatch):
    """Every CUTLASS tactic the autotuner may pick (without the fused, atomic finalize) gives the default tactic's
    bits at both NVFP4 expert shapes, so tuning changes speed only. Red when FlashInfer brings split-K, stream-K or
    atomic tactics."""
    from flashinfer.autotuner import AutoTuner
    layer = _moe_layer(name)
    x, ctx = _moe_call(layer, m, [1, 2, 3, 4] if m == 40 else [1], 7)
    ids, w = layer.route(x, ctx)
    valid, forced = {}, {}

    def choose(self, op, runners, config, inputs, **kw):
        stage = 1 if op.endswith("gemm1") else 2
        if stage not in valid:
            runners[0].gemm_idx_for_tuning = stage
            valid[stage] = runners[0].get_valid_tactics(inputs, None)
        return runners[0], forced.get(stage, -1)

    monkeypatch.setattr(AutoTuner, "choose_one", choose)
    ref = _cutlass(layer, x, ids, w)
    assert ref.float().abs().amax() > 0
    for stage in (1, 2):
        ran = 0
        for tactic in valid[stage]:
            forced.clear()
            forced[stage] = tactic
            try:
                out = _cutlass(layer, x, ids, w)
            except RuntimeError:  # a tactic this shape does not support
                continue
            ran += 1
            assert torch.equal(_bits(out), _bits(ref)), (stage, tactic)
        assert ran >= 2, (stage, valid[stage])


_LAYOUTS = {"one": [1], "four": [1, 2, 3, 4], "padded": [3, 0], "all_padded": [0, 0]}


def _path_cases(name, rows, layouts, exact_rows):
    return ([(name, r, lay, True) for r in rows for lay in layouts if r % len(_LAYOUTS[lay]) == 0]
            + [(name, r, lay, False) for r in exact_rows for lay in ("one", "padded") if r % len(_LAYOUTS[lay]) == 0])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                   reason="nvfp4_moe uses SM120's block-scaled MMA: GB10 only")
@pytest.mark.parametrize("name,rows,layout,sharing",
                         _path_cases("qwen4", (1, 3, 8, 10, 16, 24, 40, 64), _LAYOUTS, (3, 10, 40))
                         # Flash-Next: one request of 64 rows faults inside FlashInfer's CUTLASS MoE (every tactic)
                         + _path_cases("flashnext", (1, 3, 10, 40), ("one", "four", "padded"), (10, 40))
                         + [("flashnext", 64, "four", True)])
def test_nvfp4_moe_paths_bitwise(name, rows, layout, sharing, monkeypatch):
    """MoeLayer's decode/verify call, eager and replayed from a CUDA graph (the shared expert on its own stream;
    `nvfp4_moe` up to the shape's row limit, else the tuned CUTLASS tactic), equals the serial CUTLASS chain at the
    default tactic, bit for bit. Each call takes other x than the one before it, so a buffer read before its writer
    finished holds the last call's bits, not these. Red when a launch reads its inputs before they are written (PDL,
    the side stream's join) or a slot with no expert is read. Within the row limit `nvfp4_moe`'s pairs also equal
    CUTLASS's one pair at a time, with any grid height."""
    from flashinfer.autotuner import AutoTuner

    from hibana.kernels import nvfp4_moe
    layer = _moe_layer(name)
    shape = nvfp4_moe.supports(layer.w13, layer.w2, layer.topk)
    assert shape == nvfp4_moe.SHAPES.get(name) and layer.small_rows == (shape.max_rows if shape else 0)
    if not sharing:  # the exact profile: every row's top k
        monkeypatch.setattr(layer, "keep", 0)
        monkeypatch.setattr(layer, "budget", 0)
    xs = [_moe_call(layer, rows, _LAYOUTS[layout], 100 * rows + i)[0] for i in range(5)]
    ctx = _moe_call(layer, rows, _LAYOUTS[layout], 0)[1]

    def reference(x):
        with monkeypatch.context() as mp:
            mp.setattr(AutoTuner, "choose_one", lambda self, op, runners, *a, **kw: (runners[0], -1))
            ids, w = layer.route(x, ctx)
            routed = _cutlass(layer, x, ids, w)
            shared = layer.shared_down(layer.shared_gate_up(x), act=fk.ACT_SILU_MUL)
            assert layout == "all_padded" or routed.float().abs().amax() > 0
            return fk.moe_combine(routed, shared, x, layer.shared_gate_vec)

    layer(xs[0], ctx)  # warm-up: tunes the bucket's tactic
    # an eager call whose buffers reuse a block of NaN: a slot with no expert must not be read
    torch.full((rows * layer.topk, layer.hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
    got = [(xs[1], layer(xs[1], ctx))]
    torch.cuda.synchronize()
    x_in = xs[0].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(x_in, ctx)
    for x in xs[2:]:
        x_in.copy_(x)
        graph.replay()
        torch.cuda.synchronize()
        got.append((x, out.clone()))
    for x, o in got:
        assert torch.equal(_bits(o), _bits(reference(x)))
    if rows <= layer.small_rows and layout != "all_padded":
        # an x no eager call has seen, the strided grid first: its buffers hold another call's bits
        ids, _ = layer.route(xs[2], ctx, repeat=False)
        one = _nvfp4_moe(layer, xs[2], ids, 1)
        full = _nvfp4_moe(layer, xs[2], ids, layer.expert_bound(rows, ctx))
        named, pairs = _cutlass_pairs(layer, xs[2], ids)
        assert torch.equal(_bits(full[named]), _bits(one[named])) and torch.equal(_bits(full[named]), _bits(pairs))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                   reason="nvfp4_moe uses SM120's block-scaled MMA: GB10 only")
@pytest.mark.parametrize("name,tp", [("qwen4", 1), ("qwen4", 2), ("qwen4", 4), ("flashnext", 1)])
def test_nvfp4_moe_pairs_bitwise(name, tp):
    """`nvfp4_moe` at its row limit on ids routing rarely gives: one expert named by every row (several passes), a row
    naming an expert twice, the first and last expert (the plan bitmap's ends), and empty slots (id E). Each named
    pair equals CUTLASS's alone, bit for bit; an empty slot's row of the output is never written. Red when the plan
    drops a bitmap word's end, an expert's second pass rereads or skips pairs, a row's repeated expert loses a pair, or
    an empty slot is written."""
    from hibana.kernels import nvfp4_moe
    layer = _moe_layer(name, tp)
    expected_key = name if tp == 1 else f"{name}-tp{tp}"
    assert nvfp4_moe.supports(layer.w13, layer.w2, layer.topk) == nvfp4_moe.SHAPES[expected_key]
    rows, e = nvfp4_moe.MAX_ROWS, layer.experts
    g = torch.Generator(device="cuda").manual_seed(11)
    ids = torch.randint(1, e - 1, (rows, layer.topk), device="cuda", generator=g, dtype=torch.int32)
    ids[:, 0] = 5  # every row
    ids[0::2, 1], ids[1::2, 1] = 0, e - 1
    ids[3, 2] = ids[3, 3] = 7  # twice in one row
    ids[:10, -1] = e  # empty slots
    x = _moe_call(layer, rows, [1, 2, 3, 4], 12)[0]
    nan = torch.full((ids.numel(), layer.hidden), float("nan"), dtype=torch.bfloat16, device="cuda").data_ptr()
    y = _nvfp4_moe(layer, x, ids, layer.experts)
    assert y.data_ptr() == nan  # y reuses the freed NaN block, so an unwritten row reads NaN
    named, pairs = _cutlass_pairs(layer, x, ids)
    assert torch.equal(_bits(y[named]), _bits(pairs)) and y[~named].isnan().all()
