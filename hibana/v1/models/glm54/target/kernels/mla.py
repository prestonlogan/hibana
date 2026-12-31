# SPDX-License-Identifier: Apache-2.0
# Based on SGLang's glm_loop_sparse_decode.py (d02244e9373b), Apache-2.0.
# Changes: contiguous BF16-only KV, implicit causal window, compact splits and
# single-request launch geometry for the GB10.
"""Split-K sparse MLA over a first bank and an optional causal second bank."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(
    Q,
    PREFIX,
    CURRENT,
    INDEX,
    START,
    OUT,
    LSE,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PARTS: tl.constexpr,
    DUAL: tl.constexpr,
    DENSE: tl.constexpr,
    NKEY: tl.constexpr,
    DEVICE_START: tl.constexpr,
    RING: tl.constexpr,
):
    h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    part = tl.program_id(1)
    t = tl.program_id(2)
    pos = (tl.load(START) if DEVICE_START else START) + t
    n_parts: tl.constexpr = PARTS + DUAL
    ntiles: tl.constexpr = NKEY // (PARTS * BLOCK_K)
    if DUAL:
        if part == PARTS:
            bank = CURRENT
            begin = 0
            tiles = 128 // BLOCK_K
        else:
            bank = PREFIX
            begin = part * ntiles
            tiles = ntiles
    else:
        bank = PREFIX
        begin = part * ntiles
        tiles = ntiles

    d = tl.arange(0, 128)
    r = tl.arange(0, 64)
    base = Q + (t * HEADS + h[:, None]) * 576
    q0 = tl.load(base + d[None, :])
    q1 = tl.load(base + 128 + d[None, :])
    q2 = tl.load(base + 256 + d[None, :])
    q3 = tl.load(base + 384 + d[None, :])
    qr = tl.load(base + 512 + r[None, :])
    a0 = tl.zeros([BLOCK_H, 128], tl.float32)
    a1 = tl.zeros([BLOCK_H, 128], tl.float32)
    a2 = tl.zeros([BLOCK_H, 128], tl.float32)
    a3 = tl.zeros([BLOCK_H, 128], tl.float32)
    maximum = tl.full([BLOCK_H], -3.0e30, tl.float32)
    norm = tl.zeros([BLOCK_H], tl.float32)
    for j in tl.range(begin, begin + tiles, num_stages=1):
        col = j * BLOCK_K + tl.arange(0, BLOCK_K)
        if DUAL:
            if part == PARTS:
                index = pos - 127 + col
            elif DENSE:
                index = col
            else:
                index = tl.load(INDEX + t * NKEY + col)
        elif DENSE:
            index = col
        else:
            index = tl.load(INDEX + t * NKEY + col)
        valid = (index >= 0) & (index <= pos)
        slot = tl.where(valid, index, 0)
        if RING > 0:
            slot = tl.where(part == PARTS, slot % RING, slot)
        k = bank + slot[:, None] * 576
        k0 = tl.load(k + d[None, :])
        k1 = tl.load(k + 128 + d[None, :])
        k2 = tl.load(k + 256 + d[None, :])
        k3 = tl.load(k + 384 + d[None, :])
        kr = tl.load(k + 512 + r[None, :])
        score = tl.dot(q0, tl.trans(k0))
        score = tl.dot(q1, tl.trans(k1), score)
        score = tl.dot(q2, tl.trans(k2), score)
        score = tl.dot(q3, tl.trans(k3), score)
        score = tl.dot(qr, tl.trans(kr), score)
        score = tl.where(valid[None, :], score * (1.4426950408889634 / 16.0), -3.0e30)
        new_max = tl.maximum(maximum, tl.max(score, axis=1))
        alpha = tl.exp2(maximum - new_max)
        p = tl.where(valid[None, :], tl.exp2(score - new_max[:, None]), 0.0)
        norm = alpha * norm + tl.sum(p, axis=1)
        prob = p.to(tl.bfloat16)
        a0 = tl.dot(prob, k0, a0 * alpha[:, None])
        a1 = tl.dot(prob, k1, a1 * alpha[:, None])
        a2 = tl.dot(prob, k2, a2 * alpha[:, None])
        a3 = tl.dot(prob, k3, a3 * alpha[:, None])
        maximum = new_max
    denom = tl.where(norm > 0.0, norm, 1.0)
    inv = 1.0 / denom
    row = (t * n_parts + part) * HEADS + h
    if n_parts > 1:
        tl.store(LSE + row, tl.where(norm > 0.0, maximum + tl.log2(denom), -3.0e30))
    dst = OUT + row[:, None] * 512 + d[None, :]
    tl.store(dst, a0 * inv[:, None])
    tl.store(dst + 128, a1 * inv[:, None])
    tl.store(dst + 256, a2 * inv[:, None])
    tl.store(dst + 384, a3 * inv[:, None])


@triton.jit
def _merge(VALUES, LSE, OUT, HEADS: tl.constexpr, PARTS: tl.constexpr, PAD: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    t = tl.program_id(1)
    cols = tl.program_id(2) * D + tl.arange(0, D)
    part = tl.arange(0, PAD)
    row = (t * PARTS + part) * HEADS + h
    z = tl.load(LSE + row, mask=part < PARTS, other=-3.0e30)
    a = tl.load(VALUES + row[:, None] * 512 + cols[None, :], mask=part[:, None] < PARTS, other=0.0)
    w = tl.exp2(z - tl.max(z, axis=0))
    blended = tl.sum(a * w[:, None], axis=0) / tl.sum(w, axis=0)
    tl.store(OUT + (t * HEADS + h) * 512 + cols, blended)


def split_mla(q, prefix, current, indices, start, *, config=None):
    rows, heads, dim = q.shape
    if dim != 576 or heads not in (16, 32, 64) or q.dtype != torch.bfloat16:
        raise ValueError(f"Unsupported MLA shape {q.shape} or dtype {q.dtype}")
    if (
        not q.is_contiguous()
        or not prefix.is_contiguous()
        or (current is not None and not current.is_contiguous())
    ):
        raise ValueError("Contiguous [R,H,576] queries and [L,576] caches are required")
    on_device = isinstance(start, torch.Tensor)
    dual = int(current is not None)
    dense = indices is None
    if dense:
        count = 2048 if on_device else max(64, triton.next_power_of_2(start + rows))
        if count > 2048:
            raise ValueError("Dense prefix exceeds GLM topk")
    else:
        if indices.shape != (rows, 2048) or indices.dtype != torch.int32 or not indices.is_contiguous():
            raise ValueError("Expected contiguous int32 [rows,2048] indices")
        count = 2048
    if config is None:
        if heads == 16 and rows == 1:
            config = (16, 64, 4, 32)
        elif heads == 16 and rows <= 8:
            config = (16, 64, 4, 4)
        elif heads == 64 and rows == 1:
            config = (32, 32, 4, 16)
        elif heads == 64 and rows <= 8:
            config = (16, 64, 4, 4)
        else:
            config = (16, 64, 4, 1 if rows > 16 else 8)
    bh, bk, warps, parts = config
    if parts * bk > count:
        parts = count // bk
    if heads % bh or count % (parts * bk) or 128 % bk:
        raise ValueError(f"Bad split configuration {config}")
    out = torch.empty((rows, heads, 512), device=q.device, dtype=q.dtype)
    total = parts + dual
    if total > 1:
        partial = torch.empty((rows, total, heads, 512), device=q.device, dtype=torch.float32)
        normalizers = torch.empty((rows, total, heads), device=q.device, dtype=torch.float32)
    else:
        partial = normalizers = out
    _partial[(heads // bh, total, rows)](
        q,
        prefix,
        current if dual else prefix,
        indices if not dense else q,
        start,
        partial,
        normalizers,
        heads,
        bh,
        bk,
        parts,
        dual,
        dense,
        count,
        on_device,
        len(current) if dual and len(current) < len(prefix) else 0,
        num_warps=warps,
        num_stages=1,
    )
    if total > 1:
        pad = triton.next_power_of_2(total)
        tile = 512 if pad <= 8 else 256
        _merge[(heads, rows, 512 // tile)](
            partial, normalizers, out, heads, total, pad, tile, num_warps=4, num_stages=1
        )
    return out
