"""The feed-forward layers: the dense one, and 512 MXFP4 experts in a 768-wide latent beside a shared expert.

The routed experts read the residual stream before the mixer, so for a few rows they run beside it on a second CUDA
stream (model.py). Up to 64 rows go through one CUDA kernel that skips the zero columns the activation leaves; more rows
are grouped by expert and go to the tensor cores."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice as tldevice

from hibana.v1.models.nemochonk.target.config import ACTIVATION_TANH_CLAMP_SCALE
from hibana.v1.models.nemochonk.target.kernels import mxfp4_moe, nf11
from hibana.v1.models.nemochonk.target.linear import Bf16Linear, MxFp8Linear
from hibana.v1.models.nemochonk.target.wide_residual import rms_norm

PROMPT_ROWS = 256  # above this many rows the experts' second projection and the router run on the tensor cores
_INT64_MIN = tl.constexpr(-(2**63))


class DenseFfn:
    """w1, the clamped squared ReLU, w2: the dense layers and the shared expert."""

    def __init__(self, w, prefix: str, device: torch.device):
        self.w1 = MxFp8Linear.load(w, [f"{prefix}.w1"], device)
        self.w2 = MxFp8Linear.load(w, [f"{prefix}.w2"], device)
        if self.w2.six_bit is None:
            self.w2.add_by_column()

    @property
    def bytes(self) -> int:
        return self.w1.bytes + self.w2.bytes

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.w1.forward_relu2(x, ACTIVATION_TANH_CLAMP_SCALE))


@triton.jit
def _sigmoid_bias_topk_kernel(
    logits_ptr, bias_ptr, topk_weights_ptr, topk_ids_ptr,
    logits_stride, routed_scale,
    NUM_EXPERTS: tl.constexpr, TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr, BITONIC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    w_sel = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
    w_sel = tl.where(k_mask, tl.sigmoid(w_sel), 0.0)
    w_sel = (w_sel / tl.sum(w_sel, axis=0)) * routed_scale
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, w_sel, mask=k_mask)


@triton.jit
def _e2m1x2(codes):
    """Unpack uint8 E2M1x2 bytes into (even_fp16, odd_fp16) using SM12x hardware cvt.rn.f16x2.e2m1x2."""
    return tl.inline_asm_elementwise(
        """{
        .reg .b8 b0, b1, b2, b3;
        .reg .b32 r0, r1, r2, r3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 r0, b0;
        cvt.rn.f16x2.e2m1x2 r1, b1;
        cvt.rn.f16x2.e2m1x2 r2, b2;
        cvt.rn.f16x2.e2m1x2 r3, b3;
        prmt.b32 $0, r0, r1, 0x5410;
        prmt.b32 $1, r2, r3, 0x5410;
        prmt.b32 $2, r0, r1, 0x7632;
        prmt.b32 $3, r2, r3, 0x7632;
        }""",
        "=r,=r,=r,=r,r", [codes], dtype=(tl.float16, tl.float16), is_pure=True, pack=4,
    )


@triton.jit
def _bf16_router_fp32_kernel(
    x_ptr, w_ptr, out_ptr,
    sx_m, sw_n, so_m,
    N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """FP32 router logits of a few rows, read from the BF16 weight."""
    m = tl.program_id(0).to(tl.int64)
    n0 = tl.program_id(1).to(tl.int64) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        xv = tl.load(x_ptr + m * sx_m + k0 + offs_k).to(tl.float32)
        wv = tl.load(w_ptr + offs_n[:, None] * sw_n + (k0 + offs_k)[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(out_ptr + m * so_m + offs_n, acc, mask=mask_n)


@triton.jit
def _bf16_router_tc_kernel(
    x_ptr, w_ptr, out_ptr, sx_m, sw_n, so_m, M,
    N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Router logits for many rows on tensor cores: BF16 inputs, FP32 sums and output (no BF16 rounding of the logits)."""
    offs_m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(x_ptr + offs_m[:, None] * sx_m + (k0 + offs_k)[None, :], mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * sw_n + (k0 + offs_k)[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :], acc, mask=mask_m[:, None])


@triton.jit
def _mxfp4_grouped_up_flat_kernel(
    xe_ptr, xo_ptr, src_idx_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    w_ptr, s_ptr, out_ptr,
    sx_m, sw_e, sw_n, ss_e, ss_n, so_m,
    K_HALF: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
):
    """The first projection of one expert's tile of rows, with the activation; rows stay in expert order."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    src_rows = tl.load(src_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, BLOCK_KH)
    GROUPS: tl.constexpr = BLOCK_KH // 16
    offs_g = tl.arange(0, GROUPS)

    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        xe = tl.load(xe_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        xo = tl.load(xo_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf_bf = (sf_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        we_b = tl.reshape(tl.reshape(we.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        wo_b = tl.reshape(tl.reshape(wo.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc = tl.dot(xe, tl.trans(we_b), acc)
        acc = tl.dot(xo, tl.trans(wo_b), acc)

    acc_bf = acc.to(tl.bfloat16).to(tl.float32)
    c = (CLAMP_SCALE * tldevice.tanh(acc_bf * (1.0 / CLAMP_SCALE))).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, c)
    act = (r * r).to(tl.bfloat16)
    tl.store(out_ptr + pos[:, None] * so_m + offs_n[None, :], act, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _mxfp4_grouped_up_mxfp8_kernel(
    xe_ptr, xo_ptr, src_idx_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    w_ptr, s_ptr, hq_ptr, hs_ptr,
    sx_m, sw_e, sw_n, ss_e, ss_n, sh_m, shs_m,
    K_HALF: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KH: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
):
    """`_mxfp4_grouped_up_flat_kernel` with an MXFP8 output."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    src_rows = tl.load(src_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_kh = tl.arange(0, BLOCK_KH)
    GROUPS: tl.constexpr = BLOCK_KH // 16
    offs_g = tl.arange(0, GROUPS)

    w_base = w_ptr + e * sw_e + offs_n[:, None] * sw_n
    s_base = s_ptr + e * ss_e + offs_n[:, None] * ss_n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K_HALF, BLOCK_KH):
        kh = k0 + offs_kh
        xe = tl.load(xe_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        xo = tl.load(xo_ptr + src_rows[:, None] * sx_m + kh[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(w_base + kh[None, :], mask=mask_n[:, None], other=0)
        sf_u8 = tl.load(s_base + (k0 // 16 + offs_g)[None, :], mask=mask_n[:, None], other=0)
        sf_bf = (sf_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        we_b = tl.reshape(tl.reshape(we.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        wo_b = tl.reshape(tl.reshape(wo.to(tl.bfloat16), (BLOCK_N, GROUPS, 16)) * sf_bf[:, :, None], (BLOCK_N, BLOCK_KH))
        acc = tl.dot(xe, tl.trans(we_b), acc)
        acc = tl.dot(xo, tl.trans(wo_b), acc)

    acc_bf = acc.to(tl.bfloat16).to(tl.float32)
    c = (CLAMP_SCALE * tldevice.tanh(acc_bf * (1.0 / CLAMP_SCALE))).to(tl.bfloat16).to(tl.float32)
    r = tl.maximum(0.0, c)
    act = (r * r).to(tl.bfloat16).to(tl.float32)

    act_g = tl.reshape(act, (BLOCK_M, BLOCK_N // 32, 32))
    raw = tl.max(tl.abs(act_g), 2) * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = tl.where(raw == 0.0, 0, tl.minimum(exp + round_up.to(tl.int32), 254))
    inv = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    hq = tl.minimum(tl.maximum(act_g * inv[:, :, None], -448.0), 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    hq = tl.reshape(hq, (BLOCK_M, BLOCK_N))

    tl.store(hq_ptr + pos[:, None] * sh_m + offs_n[None, :], hq, mask=mask_m[:, None] & mask_n[None, :])
    g_out = n_blk * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
    tl.store(hs_ptr + pos[:, None] * shs_m + g_out[None, :], e8m0.to(tl.uint8), mask=mask_m[:, None] & (g_out[None, :] < (N // 32)))


@triton.jit
def _mxfp4_grouped_down_col_kernel(
    inter_ptr, dst_idx_ptr, weight_ptr,
    tile_expert_ptr, tile_start_ptr, tile_len_ptr,
    wc_ptr, sc_ptr, out_ptr,
    si_m, sw_e, sw_k, ss_e, ss_g, so_m,
    K: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """The second projection of one expert's tile, scaled by the routing weights, from the by-column weights."""
    tile = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e = tl.load(tile_expert_ptr + tile).to(tl.int64)
    t_start = tl.load(tile_start_ptr + tile).to(tl.int64)
    t_len = tl.load(tile_len_ptr + tile).to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < t_len
    pos = t_start + offs_m
    dst_rows = tl.load(dst_idx_ptr + pos, mask=mask_m, other=0).to(tl.int64)

    BN_HALF: tl.constexpr = BLOCK_N // 2
    offs_nh = n_blk * BN_HALF + tl.arange(0, BN_HALF)
    mask_nh = offs_nh < (N // 2)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    GROUPS: tl.constexpr = BLOCK_K // 32
    offs_g = tl.arange(0, GROUPS)

    wc_base = wc_ptr + e * sw_e
    sc_base = sc_ptr + e * ss_e
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        x_t = tl.load(inter_ptr + pos[:, None] * si_m + kk[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        codes = tl.load(wc_base + kk[:, None] * sw_k + offs_nh[None, :], mask=mask_nh[None, :], other=0)
        g_idx = (k0 // 32) + offs_g
        s_u8 = tl.load(sc_base + g_idx[:, None] * ss_g + offs_n[None, :], mask=mask_n[None, :], other=0)
        sf_bf = (s_u8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        we, wo = _e2m1x2(codes)
        w_full = tl.reshape(tl.join(we.to(tl.bfloat16), wo.to(tl.bfloat16)), (BLOCK_K, BLOCK_N))
        w_b = tl.reshape(tl.reshape(w_full, (GROUPS, 32, BLOCK_N)) * sf_bf[:, None, :], (BLOCK_K, BLOCK_N))
        acc = tl.dot(x_t, w_b, acc)

    wt = tl.load(weight_ptr + dst_rows, mask=mask_m, other=0.0).to(tl.float32)
    acc = acc * wt[:, None]
    tl.store(out_ptr + dst_rows[:, None] * so_m + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


def select_experts(logits: torch.Tensor, bias: torch.Tensor, topk: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(routing weights, expert ids) [M, topk] of router logits [M, E]."""
    m, e = logits.shape
    weights = torch.empty((m, topk), dtype=torch.float32, device=logits.device)
    ids = torch.empty((m, topk), dtype=torch.int32, device=logits.device)
    bitonic, warps = (True, 4) if m <= 256 else (False, 1)
    _sigmoid_bias_topk_kernel[(m,)](
        logits, bias, weights, ids, logits.stride(0), scale, NUM_EXPERTS=e, TOPK=topk, BLOCK_E=triton.next_power_of_2(e),
        BLOCK_K=max(triton.next_power_of_2(topk), 2), BITONIC=bitonic, num_warps=warps,
    )
    return weights, ids


def router_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """FP32 logits of BF16 rows; the kernel depends on how many there are."""
    x = x.contiguous()
    m, (n, k) = x.shape[0], w.shape
    if 32 < m <= PROMPT_ROWS:
        return F.linear(x.float(), w.float())
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if m <= 32:
        _bf16_router_fp32_kernel[(m, triton.cdiv(n, 32))](x, w, out, x.stride(0), w.stride(0), out.stride(0),
                                                          N=n, K=k, BLOCK_N=32, BLOCK_K=256, num_warps=4)
    else:
        _bf16_router_tc_kernel[(triton.cdiv(m, 128), n // 64)](x, w, out, x.stride(0), w.stride(0), out.stride(0), m, N=n, K=k,
                                                               BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=3)
    return out


class Experts:
    """The 512 routed experts, MXFP4; the second projection is stored by input column."""

    def __init__(self, w, prefix: str, target, device: torch.device):
        e, i, l = target.num_experts, target.moe_intermediate_size, target.moe_latent_size
        self.count, self.inter, self.latent = e, i, l
        parts = {"w1.weight": (i, l // 2), "w1.weight_scale": (i, l // 32), "w2.weight": (l, i // 2), "w2.weight_scale": (l, i // 32)}
        loaded = {name: torch.empty((e, *shape), dtype=torch.uint8, device=device) for name, shape in parts.items()}
        for name, rows in loaded.items():
            for j in range(e):
                rows[j].copy_(w.get(f"{prefix}.experts.{j}.{name}"), non_blocking=True)
        self.w1, self.s1 = loaded["w1.weight"], loaded["w1.weight_scale"]
        self.w2, self.s2 = mxfp4_moe.by_column(loaded["w2.weight"], loaded["w2.weight_scale"])

    @property
    def bytes(self) -> int:
        return sum(t.numel() for t in (self.w1, self.s1, self.w2, self.s2))

    def __call__(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """x [M, latent] BF16; ids and weights [M, topk]: each row's weighted sum over its experts, BF16."""
        if x.shape[0] <= mxfp4_moe.MAX_ROWS:
            return mxfp4_moe.experts(x, ids, weights, self.w1, self.s1, self.w2, self.s2, ACTIVATION_TANH_CLAMP_SCALE)
        return self._grouped(x, ids, weights)

    def _tiles(self, counts: torch.Tensor, starts: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The (expert, first pair, pairs) of each tile of up to `rows` pairs, int32."""
        n = (counts + rows - 1) // rows
        total = int(n.sum())
        experts = torch.repeat_interleave(torch.arange(self.count, dtype=torch.int32, device=counts.device), n, output_size=total)
        first = n.cumsum(0) - n
        start = starts[experts] + (torch.arange(total, device=counts.device) - first[experts]) * rows
        return experts, start.to(torch.int32), (starts[experts] + counts[experts] - start).clamp(max=rows).to(torch.int32)

    def _grouped(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Prompt rows: the (row, expert) pairs sorted by expert, each expert's in tiles."""
        (m, topk), d = ids.shape, x.device
        order = torch.argsort(ids.reshape(-1))
        pair, row = order.to(torch.int32), (order // topk).to(torch.int32)
        counts = torch.bincount(ids.reshape(-1), minlength=self.count)
        starts = counts.cumsum(0) - counts
        even, odd = x[:, 0::2].contiguous(), x[:, 1::2].contiguous()
        first = (self.w1, self.s1)
        first_strides = (even.stride(0), self.w1.stride(0), self.w1.stride(1), self.s1.stride(0), self.s1.stride(1))
        up = dict(K_HALF=self.latent // 2, N=self.inter, BLOCK_KH=64, CLAMP_SCALE=ACTIVATION_TANH_CLAMP_SCALE, num_warps=4)
        if m > PROMPT_ROWS:
            values = torch.empty((m * topk, self.inter), dtype=torch.float8_e4m3fn, device=d)
            exponents = torch.empty((m * topk, self.inter // 32), dtype=torch.uint8, device=d)
            tiles = self._tiles(counts, starts, 32)
            _mxfp4_grouped_up_mxfp8_kernel[(tiles[0].numel(), triton.cdiv(self.inter, 256))](
                even, odd, row, *tiles, *first, values, exponents, *first_strides, values.stride(0), exponents.stride(0),
                BLOCK_M=32, BLOCK_N=256, num_stages=3, **up)
            return mxfp4_moe.prefill_module().down_and_combine(
                values, exponents, ids.contiguous(), weights.contiguous(), pair,
                *self._tiles(counts, starts, mxfp4_moe.PREFILL_ROWS), self.w2, self.s2)
        inter = torch.empty((m * topk, self.inter), dtype=x.dtype, device=d)
        out = torch.empty((m * topk, self.latent), dtype=torch.float32, device=d)
        tiles = self._tiles(counts, starts, 16)
        _mxfp4_grouped_up_flat_kernel[(tiles[0].numel(), triton.cdiv(self.inter, 64))](
            even, odd, row, *tiles, *first, inter, *first_strides, inter.stride(0), BLOCK_M=16, BLOCK_N=64, num_stages=2, **up)
        _mxfp4_grouped_down_col_kernel[(tiles[0].numel(), triton.cdiv(self.latent, 64))](
            inter, pair, weights.reshape(-1).contiguous(), *tiles, self.w2, self.s2, out, inter.stride(0),
            self.w2.stride(0), self.w2.stride(1), self.s2.stride(0), self.s2.stride(1), out.stride(0),
            K=self.inter, N=self.latent, BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, num_warps=4, num_stages=2)
        return out.view(m, topk, self.latent).sum(dim=1).to(x.dtype)


class Moe:
    """The routed experts (`routed`, on the residual stream before the mixer) and the shared expert (`shared`, after it)."""

    def __init__(self, w, prefix: str, device: torch.device, target):
        self.topk, self.scale, self.eps = target.experts_per_token, target.routed_scaling_factor, target.rms_norm_eps
        self.gate = w.get(f"{prefix}.gate.weight").to(device=device, dtype=torch.bfloat16).contiguous()
        self.bias = w.get(f"{prefix}.router_biases").to(device=device, dtype=torch.float32).contiguous()
        self.down = Bf16Linear.load(w, [f"{prefix}.routed_expert_down_proj.weight"], device)
        self.norm = w.get(f"{prefix}.routed_expert_norm.weight").to(device).contiguous()
        self.up = Bf16Linear.load(w, [f"{prefix}.routed_expert_up_proj.weight"], device).add_asymmetric()
        self.shared = DenseFfn(w, f"{prefix}.shared_experts", device)
        self.shortcut_norm = w.get(f"{prefix}.shortcut_moe_pre_norm.weight").to(device).contiguous()
        self.route_down = nf11.pack(torch.cat([self.gate, self.down.weight]))
        self.experts = Experts(w, prefix, target, device)

    @property
    def bytes(self) -> int:
        return (self.gate.numel() * 2 + self.bias.numel() * 4 + self.down.bytes + self.route_down.bytes + self.up.bytes
                + self.shared.bytes + self.experts.bytes)

    def routed(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        if rows <= nf11.ROUTE_ROWS:
            biased, scores, latent = nf11.route_down(x, self.route_down, self.bias)
            weights, ids = mxfp4_moe.topk_512(biased, scores, self.topk, self.scale)
        else:
            if rows <= mxfp4_moe.ROUTE_ROWS:
                weights, ids = mxfp4_moe.route_512(x, self.gate, self.bias, self.topk, self.scale)
            else:
                weights, ids = select_experts(router_logits(x, self.gate), self.bias, self.topk, self.scale)
            latent = self.down(x)
        return self.up(rms_norm(self.experts(latent, ids, weights), self.norm, self.eps))
