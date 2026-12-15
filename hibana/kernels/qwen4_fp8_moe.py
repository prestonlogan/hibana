# SPDX-License-Identifier: Apache-2.0
"""SM120/121 Qwen4 SwiGLU block-FP8 routed MoE (`csrc/qwen4_fp8_moe.cu`)."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("csrc") / "qwen4_fp8_moe.cu"
MAX_ROWS = 64
_BUFFERS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_qwen4_fp8_moe_{revision}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


def _workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    buf = _BUFFERS.get(device)
    if buf is None:
        nbytes = _module().qwen4_fp8_moe_scratch_bytes(MAX_ROWS)
        scratch = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        counters = torch.zeros((1024,), dtype=torch.int32, device=device)
        buf = (scratch, counters)
        _BUFFERS[device] = buf
    return buf


def pack_fp8_weight(w: torch.Tensor) -> torch.Tensor:
    """Pack a row-major FP8 projection into the tile layout consumed by the CUDA kernel."""
    e, rows, cols = w.shape
    x = w.reshape(e, rows // 16, 2, 8, cols // 128, 2, 4, 4, 4)
    return x.permute(0, 1, 4, 2, 5, 3, 7, 6, 8).contiguous().reshape(e, rows, cols)


def qwen4_fp8_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    """Routed block-FP8 SwiGLU MoE for Qwen4 (E=256, H=2048, I=512, M<=64, topk<=8)."""
    scratch, counters = _workspace(x.device)
    fast = os.environ.get("HIBANA_MOE_SMALLM_FAST", "0") == "1" and x.shape[0] <= 4
    fn = _module().qwen4_fp8_moe_smallm if fast else _module().qwen4_fp8_moe
    return fn(
        x.contiguous(),
        ids.to(torch.int32).contiguous(),
        weights.to(torch.float32).contiguous(),
        w13.contiguous(),
        s13.contiguous(),
        w2.contiguous(),
        s2.contiguous(),
        scratch,
        counters,
    )


def _quant_blocks(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    z = x.float().reshape(x.shape[0], -1, group)
    scale = (z.abs().amax(dim=2) / 448.0).clamp_min(1e-12)
    q = (z / scale[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(x.shape).contiguous(), scale.contiguous()


_PERM_TABLES: dict[torch.device, torch.Tensor] = {}


def _packed_perm(device: torch.device) -> torch.Tensor:
    table = _PERM_TABLES.get(device)
    if table is None:
        ri = torch.arange(16, dtype=torch.int32).reshape(16, 1)
        cr = torch.arange(128, dtype=torch.int32).reshape(1, 128)
        half = ri // 8
        g = ri % 8
        unit = cr // 16
        byte = cr % 16
        uh = unit // 4
        uc = unit % 4
        t = byte // 4
        z = byte % 4
        lane = g * 4 + t
        chunk = half * 2 + uh
        table = (chunk * 512 + lane * 16 + uc * 4 + z).reshape(-1).contiguous().to(device)
        _PERM_TABLES[device] = table
    return table


def _triton_gemm():
    import triton
    import triton.language as tl

    @triton.jit
    def fp8_block_gemm(xq, xs, w, ws, perm, out, M, N, K,
                       stride_xm, stride_xk, stride_wn, stride_wk, stride_om, stride_on,
                       XGROUP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        nm = tl.cdiv(M, BM)
        pid_m = pid % nm
        pid_n = pid // nm
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, K // BK):
            xm = rm[:, None] < M
            xb = tl.load(xq + rm[:, None] * stride_xm + (kb * BK + rk)[None, :] * stride_xk,
                         mask=xm, other=0.0)
            row = rn[:, None]
            col = (kb * BK + rk)[None, :]
            ri = row % 16
            cr = col % 128
            inner = tl.load(perm + ri * 128 + cr)
            woff = ((row // 16) * (K // 128) + col // 128) * 2048 + inner
            wb = tl.load(w + woff)
            part = tl.dot(xb, tl.trans(wb), out_dtype=tl.float32)
            xcol = (kb * BK) // XGROUP
            xscale = tl.load(xs + rm * (K // XGROUP) + xcol, mask=rm < M, other=0.0)
            wscale = tl.load(ws + (pid_n * (K // 128)) + (kb * BK) // 128)
            acc += part * xscale[:, None] * wscale
        tl.store(out + rm[:, None] * stride_om + rn[None, :] * stride_on, acc,
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    return fp8_block_gemm


_GEMM = None


def _fp8_block_gemm(xq: torch.Tensor, xs: torch.Tensor, w: torch.Tensor, ws: torch.Tensor,
                    out: torch.Tensor, xgroup: int) -> torch.Tensor:
    global _GEMM
    if _GEMM is None:
        _GEMM = _triton_gemm()
    import triton
    M, K = xq.shape
    N = w.shape[0]
    BM, BN, BK = 32, 128, 64
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    perm = _packed_perm(xq.device)
    _GEMM[grid](xq, xs, w, ws, perm, out, M, N, K,
                xq.stride(0), xq.stride(1), w.stride(0), w.stride(1), out.stride(0), out.stride(1),
                XGROUP=xgroup, BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=2)
    return out


@lru_cache(maxsize=1)
def _grouped_prefill_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def quant_blocks(X, Q, S, stride_x, NB, K: tl.constexpr, GROUP: tl.constexpr):
        pid = tl.program_id(0)
        row = pid // NB
        blk = pid % NB
        cols = tl.arange(0, GROUP)
        x = tl.load(X + row * stride_x + blk * GROUP + cols).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), 0) * (1.0 / 448.0), 1.0e-12)
        q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0)
        tl.store(S + row * NB + blk, scale)
        tl.store(Q + row * K + blk * GROUP + cols, q.to(tl.float8e4nv))

    @triton.jit
    def grouped_upgate(XQ, XS, ORDER, W, WS, PERM, TILE_E, TILE_START, TILE_END, HQ, HS,
                       TOPK, N, K, I, NHB,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, XGROUP: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // NHB
        hb = pid % NHB
        expert = tl.load(TILE_E + tile)
        if expert < 0:
            return
        start = tl.load(TILE_START + tile)
        end = tl.load(TILE_END + tile)
        rows = start + tl.arange(0, BM)
        valid = rows < end
        pair = tl.load(ORDER + rows, mask=valid, other=0).to(tl.int32)
        token = pair // TOPK
        rn = tl.arange(0, BN)
        rk = tl.arange(0, BK)
        n0 = hb * BN
        row_up = n0 + rn
        row_gate = I + n0 + rn
        acc_up = tl.zeros((BM, BN), dtype=tl.float32)
        acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
        e64 = expert.to(tl.int64)
        wbase = W + e64 * N * K
        sbase = WS + e64 * (N // 128) * (K // 128)
        for kb in range(0, K // BK):
            col = kb * BK + rk
            xb = tl.load(XQ + token[:, None].to(tl.int64) * K + col[None, :], mask=valid[:, None], other=0.0)
            riu = row_up[:, None] % 16
            cru = col[None, :] % 128
            inneru = tl.load(PERM + riu * 128 + cru)
            offu = ((row_up[:, None] // 16) * (K // 128) + col[None, :] // 128) * 2048 + inneru
            wu = tl.load(wbase + offu)
            rig = row_gate[:, None] % 16
            crg = col[None, :] % 128
            innerg = tl.load(PERM + rig * 128 + crg)
            offg = ((row_gate[:, None] // 16) * (K // 128) + col[None, :] // 128) * 2048 + innerg
            wg = tl.load(wbase + offg)
            part_up = tl.dot(xb, tl.trans(wu), out_dtype=tl.float32)
            part_gate = tl.dot(xb, tl.trans(wg), out_dtype=tl.float32)
            xcol = (kb * BK) // XGROUP
            xscale = tl.load(XS + token * (K // XGROUP) + xcol, mask=valid, other=0.0)
            wcol = (kb * BK) // 128
            sw_up = tl.load(sbase + (n0 // 128) * (K // 128) + wcol)
            sw_gate = tl.load(sbase + ((I + n0) // 128) * (K // 128) + wcol)
            acc_up += part_up * xscale[:, None] * sw_up
            acc_gate += part_gate * xscale[:, None] * sw_gate
        gate = acc_gate * (1.0 / (1.0 + tl.exp(-acc_gate)))
        h = gate * acc_up
        amax = tl.max(tl.abs(h), 1)
        scale = tl.maximum(amax * (1.0 / 448.0), 1.0e-12)
        q = tl.minimum(tl.maximum(h / scale[:, None], -448.0), 448.0)
        cols = n0 + rn
        tl.store(HQ + pair[:, None].to(tl.int64) * I + cols[None, :], q.to(tl.float8e4nv), mask=valid[:, None])
        tl.store(HS + pair * (I // 64) + hb, scale, mask=valid)

    @triton.jit
    def grouped_down(HQ, HS, ORDER, WEIGHTS, W, WS, PERM, TILE_E, TILE_START, TILE_END, Y,
                     TOPK, N, K, NHB,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, XGROUP: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // NHB
        hb = pid % NHB
        expert = tl.load(TILE_E + tile)
        if expert < 0:
            return
        start = tl.load(TILE_START + tile)
        end = tl.load(TILE_END + tile)
        rows = start + tl.arange(0, BM)
        valid = rows < end
        pair = tl.load(ORDER + rows, mask=valid, other=0).to(tl.int32)
        token = pair // TOPK
        rw = tl.load(WEIGHTS + pair, mask=valid, other=0.0)
        rn = hb * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        e64 = expert.to(tl.int64)
        wbase = W + e64 * N * K
        sbase = WS + e64 * (N // 128) * (K // 128)
        for kb in range(0, K // BK):
            col = kb * BK + rk
            xb = tl.load(HQ + pair[:, None].to(tl.int64) * K + col[None, :], mask=valid[:, None], other=0.0)
            ri = rn[:, None] % 16
            cr = col[None, :] % 128
            inner = tl.load(PERM + ri * 128 + cr)
            woff = ((rn[:, None] // 16) * (K // 128) + col[None, :] // 128) * 2048 + inner
            wb = tl.load(wbase + woff)
            part = tl.dot(xb, tl.trans(wb), out_dtype=tl.float32)
            xcol = (kb * BK) // XGROUP
            xscale = tl.load(HS + pair * (K // XGROUP) + xcol, mask=valid, other=0.0)
            wcol = (kb * BK) // 128
            wscale = tl.load(sbase + (hb * BN // 128) * (K // 128) + wcol)
            acc += part * xscale[:, None] * wscale
        tl.store(Y + pair[:, None].to(tl.int64) * N + rn[None, :], acc * rw[:, None], mask=valid[:, None])

    return quant_blocks, grouped_upgate, grouped_down


def _quant_blocks_fast(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    quant, _, _ = _grouped_prefill_kernels()
    m, k = x.shape
    q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m, k // group), device=x.device, dtype=torch.float32)
    quant[(m * (k // group),)](x, q, scales, x.stride(0), k // group, K=k, GROUP=group, num_warps=1)
    return q, scales


def _tile_plan(flat_ids: torch.Tensor, experts: int, block_m: int):
    """Fixed-shape expert tile metadata for sorted token-expert pairs, with no host synchronization."""
    device = flat_ids.device
    pairs = flat_ids.numel()
    order = torch.argsort(flat_ids)
    counts = torch.bincount(flat_ids, minlength=experts)
    starts = torch.cumsum(counts, 0) - counts
    tiles_per = (counts + (block_m - 1)) // block_m
    tile_base = torch.cumsum(tiles_per, 0) - tiles_per
    max_tiles = pairs // block_m + experts + 1
    max_local = (pairs + block_m - 1) // block_m
    expert_ids = torch.arange(experts, device=device, dtype=torch.int64).reshape(experts, 1)
    local = torch.arange(max_local, device=device, dtype=torch.int64).reshape(1, max_local)
    valid = local < tiles_per.reshape(experts, 1)
    global_tile = tile_base.reshape(experts, 1) + local
    scatter_at = torch.where(valid, global_tile, torch.full_like(global_tile, max_tiles)).reshape(-1)
    tile_expert = torch.full((max_tiles + 1,), -1, device=device, dtype=torch.int32)
    tile_start = torch.zeros((max_tiles + 1,), device=device, dtype=torch.int32)
    tile_end = torch.zeros((max_tiles + 1,), device=device, dtype=torch.int32)
    src_expert = torch.where(valid, expert_ids, torch.full_like(expert_ids, -1)).reshape(-1).to(torch.int32)
    first = starts.reshape(experts, 1) + local * block_m
    last = torch.minimum(starts.reshape(experts, 1) + counts.reshape(experts, 1), first + block_m)
    src_start = torch.where(valid, first, torch.zeros_like(first)).reshape(-1).to(torch.int32)
    src_end = torch.where(valid, last, torch.zeros_like(last)).reshape(-1).to(torch.int32)
    tile_expert.scatter_(0, scatter_at, src_expert)
    tile_start.scatter_(0, scatter_at, src_start)
    tile_end.scatter_(0, scatter_at, src_end)
    return order, tile_expert[:-1], tile_start[:-1], tile_end[:-1], max_tiles


def qwen4_fp8_moe_prefill(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    """Grouped block-FP8 MoE for wide prefill calls, using Triton tensor-core GEMMs."""
    if x.shape[0] <= MAX_ROWS:
        return qwen4_fp8_moe(x, ids, weights, w13, s13, w2, s2)
    x = x.contiguous()
    ids = ids.to(torch.int32).contiguous()
    weights = weights.to(torch.float32).contiguous()
    hidden, inter = x.shape[1], w2.shape[2]
    experts, topk = w13.shape[0], ids.shape[1]
    rows_in, _ = x.shape
    flat_ids = ids.reshape(-1)
    flat_weights = weights.reshape(-1)
    pairs = flat_ids.numel()
    xq, xs = _quant_blocks_fast(x, 128)
    order, tile_expert, tile_start, tile_end, max_tiles = _tile_plan(flat_ids, experts, 32)
    hq = torch.empty((pairs, inter), device=x.device, dtype=torch.float8_e4m3fn)
    hs = torch.empty((pairs, inter // 64), device=x.device, dtype=torch.float32)
    y = torch.empty((pairs, hidden), device=x.device, dtype=torch.float32)
    perm = _packed_perm(x.device)
    _, upgate, down = _grouped_prefill_kernels()
    up_blocks = inter // 64
    upgate[(max_tiles * up_blocks,)](
        xq, xs, order, w13, s13, perm, tile_expert, tile_start, tile_end, hq, hs,
        topk, w13.shape[1], hidden, inter, up_blocks,
        BM=32, BN=64, BK=64, XGROUP=128, num_warps=4, num_stages=2,
    )
    down_blocks = hidden // 128
    down[(max_tiles * down_blocks,)](
        hq, hs, order, flat_weights, w2, s2, perm, tile_expert, tile_start, tile_end, y,
        topk, hidden, inter, down_blocks,
        BM=32, BN=128, BK=64, XGROUP=64, num_warps=4, num_stages=2,
    )
    out = y.view(rows_in, topk, hidden).sum(dim=1)
    return out.to(torch.bfloat16)
