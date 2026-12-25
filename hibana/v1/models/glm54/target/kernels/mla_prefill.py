"""TP4 sparse prefill on GB10 with eager BF16 probability rounding.

Keep the sparse KV indirect in both products. The FP32 score tile fits
alongside a 16K prefix in GB10's L2. Reuse it for the joint softmax
and cast probabilities to BF16 inside the second pass.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from hibana.v1.models.glm54.target.kernels.mla_ordered import _offsets
from hibana.v1.models.glm54.target.kernels.prefill_softmax import probabilities, probability_buffer

# The paired loader handles only full 512-row tiles. Each 48-row block
# keeps the 16-head products aligned across GB10, leaving 32 rows at the end.
PAIR_ROWS = 48


@triton.jit
def _scores(
    Q,
    PREFIX,
    CURRENT,
    INDEX,
    START,
    OUT,
    STRIDE: tl.constexpr,
    RING: tl.constexpr,
    DEVICE_START: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(1)
    base = tl.program_id(0) * B
    col = base + tl.arange(0, B)
    pos = row + (tl.load(START) if DEVICE_START else START)
    if STRIDE == 2048:
        bank = PREFIX
        key = tl.load(INDEX + row * 2048 + col).to(tl.int32)
    else:
        if base < 2048:
            bank = PREFIX
            key = tl.load(INDEX + row * 2048 + col).to(tl.int32)
        else:
            bank = CURRENT
            key = pos - 127 + col - 2048
    valid = (key >= 0) & (key <= pos)
    slot = tl.where(valid, key, 0)
    if RING:
        slot = tl.where(base >= 2048, slot % RING, slot)
    head = row * 16 + tl.arange(0, 16)
    q = Q + head[:, None] * 576
    k = bank + slot[:, None] * 576
    acc = tl.full((16, B), 0.0, tl.float32)
    for j in tl.static_range(4):
        d = tl.arange(0, 128) + j * 128
        x = tl.load(q + d[None, :])
        y = tl.load(k + d[None, :])
        acc = tl.dot(x, tl.trans(y), acc)
    d = tl.arange(0, 64) + 512
    x = tl.load(q + d[None, :])
    y = tl.load(k + d[None, :])
    acc = tl.dot(x, tl.trans(y), acc)
    tl.store(
        OUT + head[:, None] * STRIDE + col[None, :], tl.where(valid[None, :], acc * 0.0625, -float("inf"))
    )


@triton.jit
def _pv(w, v, acc, TRANSPOSE: tl.constexpr):
    if TRANSPOSE:
        return tl.trans(tl.dot(tl.trans(v), tl.trans(w), tl.trans(acc)))
    return tl.dot(w, v, acc)


@triton.jit
def _values(
    P,
    PREFIX,
    CURRENT,
    INDEX,
    START,
    OUT,
    STRIDE: tl.constexpr,
    RING: tl.constexpr,
    DEVICE_START: tl.constexpr,
    KEYS: tl.constexpr,
    D: tl.constexpr,
    PITCH: tl.constexpr = 0,
    BY_CHANNEL: tl.constexpr = False,
    TRANSPOSE: tl.constexpr = False,
):
    row = tl.program_id(0 if BY_CHANNEL else 1)
    head = row * 16 + tl.arange(0, 16)
    c = tl.program_id(1 if BY_CHANNEL else 0) * D + tl.arange(0, D)
    pos = row + (tl.load(START) if DEVICE_START else START)
    prob = P + head[:, None] * (PITCH if PITCH else STRIDE)
    acc = tl.full((16, D), 0.0, tl.float32)
    for j in tl.range(0, 2048, KEYS):
        offsets = j + tl.arange(0, KEYS)
        key = tl.load(INDEX + row * 2048 + offsets).to(tl.int32)
        slot = tl.where((key >= 0) & (key <= pos), key, 0)
        w = tl.load(prob + offsets[None, :]).to(tl.bfloat16)
        v = tl.load(PREFIX + slot[:, None] * 576 + c[None, :])
        acc = _pv(w, v, acc, TRANSPOSE)
    if STRIDE > 2048:
        for j in tl.static_range(0, 128, KEYS):
            offsets = j + tl.arange(0, KEYS)
            slot = tl.maximum(0, pos - 127 + offsets)
            if RING:
                slot = slot % RING
            w = tl.load(prob + 2048 + offsets[None, :]).to(tl.bfloat16)
            v = tl.load(CURRENT + slot[:, None] * 576 + c[None, :])
            acc = _pv(w, v, acc, TRANSPOSE)
    tl.store(OUT + head[:, None] * 512 + c[None, :], acc)


def _small_window(q, current, start, ring, scores):
    # The pinned cuBLAS uses a different summation order for the small
    # 128-column product. Overwrite that slice before joint softmax.
    window = _offsets(len(q), q.device) + start
    slots = window.clamp_min(0)
    if ring:
        slots.remainder_(ring)
    local = current.index_select(0, slots.flatten()).view(len(q), 128, 576)
    logits = torch.bmm(q, local.transpose(1, 2), out_dtype=torch.float32)
    logits.mul_(0.0625).masked_fill_(window[:, None, :] < 0, -torch.inf)
    scores[:, :, 2048:].copy_(logits)


def _long_pair(n, start):
    """The ordinary paired dispatch stops at 17,408. Extend full static tiles only."""
    if n != 512 or type(start) is not int or not 17408 < start + n <= 32768:
        return False
    from hibana.v1.models.glm54.target import attention

    return attention._PREFILL == "paired" and os.environ.get("GLM54_PREFILL_LONG") == "paired"


def prefill_mla(q, prefix, current, indices, start, *, paired=False):
    """Match attend(..., block=32) on TP4 sparse batches of at most 512 rows.

    The caller owns valid KV through start + n. With a CUDA cursor the
    caller also owns bounds checks on each replay. As in eager, invalid
    indices use slot zero so that position must be initialized.
    """
    n, heads, dim = q.shape
    if not (1 <= n <= 512 and heads == 16 and dim == 576 and q.is_cuda):
        raise ValueError("Expected TP4 CUDA queries [1..512,16,576]")
    if indices is None or indices.shape != (n, 2048) or indices.dtype not in (torch.int16, torch.int32):
        raise ValueError("Expected int16 or int32 sparse indices [rows,2048]")
    if indices.dtype == torch.int16 and (n != 512 or isinstance(start, torch.Tensor) or start + n > 32768):
        raise ValueError("Int16 positions require full static tiles below position 32768")
    dual = current is not None
    ring = len(current) if dual and len(current) < len(prefix) else 0
    if ring and n + 127 > ring:
        raise ValueError("Too few current bank slots to retain the 127-row history")
    cur = current if dual else prefix
    for t in (q, prefix, cur, indices):
        if not t.is_contiguous() or t.device != q.device:
            raise ValueError("Expected contiguous tensors on one device")
    if any(t.dtype != torch.bfloat16 for t in (q, prefix, cur)):
        raise ValueError("Expected BF16 queries and banks")
    if prefix.shape != (len(prefix), 576) or cur.shape != (len(cur), 576):
        raise ValueError("Expected compressed KV with 576 columns")
    dynamic = isinstance(start, torch.Tensor)
    if dynamic:
        if start.device != q.device or start.numel() != 1 or start.dtype != torch.int32:
            raise ValueError("Expected a single int32 cursor on the query device")
    elif start < 0 or start + n > len(prefix):
        raise ValueError("Query span outside prefix")
    # Eager uses groups of 32. cuBLAS changes reduction order for a small
    # final group in the output BMM (<6) or the 128-column score BMM (<14).
    paired = paired or _long_pair(n, start)
    block = PAIR_ROWS if paired else 32
    tail = n % block
    main = n - tail if tail < 6 else n
    if main != n:
        from hibana.v1.models.glm54.target.attention import attend

        if not main:
            return attend(q, prefix, current, indices, start)
    stride = 2176 if dual else 2048
    if paired and not dynamic and n == 512 and 17408 < start + n <= 32768:
        stripes = os.environ.get("GLM54_PREFILL_STRIPES", "0")
        if stripes not in ("0", "1"):
            raise ValueError("Expected GLM54_PREFILL_STRIPES=0 or 1")
        if (
            stripes == "1"
            and block == 48
            and os.environ.get("GLM54_PREFILL_SOFTMAX") == "bf16"
            and os.environ.get("GLM54_PREFILL_SCORES") == "split-shift"
            and os.environ.get("GLM54_PREFILL_VALUES") == "shared-block"
            and (q.data_ptr() | prefix.data_ptr() | cur.data_ptr()) % 16 == 0
        ):
            from hibana.v1.models.glm54.target.kernels.long_prefill import striped

            return striped(q, prefix, current, indices, start, ring)
    out = q.new_empty(n, 16, 512)
    scratch = torch.empty((min(main, block), 16, stride), dtype=torch.float32, device=q.device)
    buffer = probability_buffer(scratch)
    # On full tiles with BF16 probabilities, issue neighboring rows of one
    # channel block together to reuse compressed KV in L2. The transposed
    # MMA helps short recurrent contexts with high overlap between queries.
    blocked = n == 512 and buffer.dtype == torch.bfloat16 and not dynamic
    transpose = blocked and dual and start < 8192
    by_channel = blocked and not transpose
    shared = None
    if paired and blocked:
        mode = os.environ.get("GLM54_PREFILL_VALUES", "triton")
        if mode not in ("triton", "shared", "shared-block"):
            raise ValueError("Expected GLM54_PREFILL_VALUES=triton, shared or shared-block")
        # Each CTA processes a multiple of eight queries and issues aligned
        # 16-byte copies. Keep the original path for offset storage views.
        if mode != "triton" and block % 8 == 0 and (prefix.data_ptr() | cur.data_ptr()) % 16 == 0:
            from hibana.v1.models.glm54.target.kernels import pair_values

            shared = pair_values.module()
            # The two layouts have distinct, stable module identities, so
            # group_maps never reuses an eight-row map for a whole block.
            if mode == "shared-block" and block == 48:
                shared = shared.block
    if paired:
        from hibana.v1.models.glm54.target.kernels import pair_keys, prefill_maps

        packed, counts, gather = prefill_maps.prepare(indices, start, pair_keys.module(), shared)
    for lo in range(0, main, block):
        rows = min(main - lo, block)
        scores = scratch[:rows]
        cursor = start + lo if lo else start
        if paired:
            pair_keys.scores(
                q[lo:], prefix, cur, cursor, indices[lo:], packed[lo:], counts[lo // 2 :], ring, scores
            )
        else:
            _scores[(stride // 64, rows)](
                q[lo:],
                prefix,
                cur,
                indices[lo:],
                cursor,
                scores,
                stride,
                ring,
                dynamic,
                64,
                num_warps=8,
                num_stages=1,
            )
        if dual and rows < 14:
            _small_window(q[lo : lo + rows], cur, cursor, ring, scores)
        weights = probabilities(scores, buffer)
        if shared is not None:
            shared.apply(weights, prefix, cur, gather[lo:], counts[lo // 2 :], cursor, out[lo:])
            continue
        _values[(rows, 8) if by_channel else (4, rows)](
            weights,
            prefix,
            cur,
            indices[lo:],
            cursor,
            out[lo:],
            stride,
            ring,
            dynamic,
            32 if blocked else 64,
            64 if by_channel else 128,
            PITCH=weights.stride(1),
            BY_CHANNEL=by_channel,
            TRANSPOSE=transpose,
            num_warps=4,
            num_stages=5 if blocked else 3,
        )
    if main != n:
        out[main:].copy_(attend(q[main:], prefix, current, indices[main:], start + main))
    return out


@triton.jit(do_not_specialize_on_alignment=["START"])
def _dense_score(Q, KV, START, OUT, STRIDE, M: tl.constexpr, N: tl.constexpr):
    """Share each key tile across M / 16 adjacent queries on the dense prefix."""
    y = tl.program_id(1)
    x = tl.program_id(0)
    heads = y * M + tl.arange(0, M)
    keys = x * N + tl.arange(0, N)
    dst = OUT + heads[:, None] * STRIDE + keys[None, :]
    if x * N >= START + (y + 1) * (M // 16):
        tl.store(dst, tl.full((M, N), -float("inf"), tl.float32))
        return
    q = Q + heads[:, None] * 576
    k = KV + keys[:, None] * 576
    acc = tl.zeros((M, N), tl.float32)
    for j in tl.range(0, 576, 64):
        d = j + tl.arange(0, 64)
        a = tl.load(q + d[None, :])
        b = tl.load(k + d[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    valid = keys[None, :] <= START + heads[:, None] // 16
    tl.store(dst, tl.where(valid, acc * 0.0625, -float("inf")))


@triton.jit(do_not_specialize_on_alignment=["START"])
def _dense_window(Q, KV, START, OUT, STRIDE, RING: tl.constexpr):
    """The second bank contributes 128 position-dependent columns before softmax."""
    row = tl.program_id(1)
    head = row * 16 + tl.arange(0, 16)
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    pos = START + row - 127 + col
    slots = tl.maximum(pos, 0)
    if RING:
        slots = slots % RING
    q = Q + head[:, None] * 576
    k = KV + slots[:, None] * 576
    acc = tl.zeros((16, 64), tl.float32)
    for j in tl.static_range(0, 512, 128):
        d = j + tl.arange(0, 128)
        a = tl.load(q + d[None, :])
        b = tl.load(k + d[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    d = 512 + tl.arange(0, 64)
    a = tl.load(q + d[None, :])
    b = tl.load(k + d[None, :])
    acc = tl.dot(a, tl.trans(b), acc)
    dst = OUT + (head[:, None] + 1) * STRIDE - 128 + col[None, :]
    tl.store(dst, tl.where(pos[None, :] >= 0, acc * 0.0625, -float("inf")))


@triton.jit(do_not_specialize_on_alignment=["START"])
def _dense_values(
    P, PREFIX, CUR, START, OUT, LENGTH, STRIDE, M: tl.constexpr, RING: tl.constexpr, DUAL: tl.constexpr
):
    y = tl.program_id(1)
    heads = y * M + tl.arange(0, M)
    cols = tl.program_id(0) * 128 + tl.arange(0, 128)
    p = P + heads[:, None] * STRIDE
    stop = tl.minimum(LENGTH, tl.cdiv(START + (y + 1) * (M // 16), 32) * 32)
    acc = tl.zeros((M, 128), tl.float32)
    for j in tl.range(0, stop, 32):
        index = j + tl.arange(0, 32)
        w = tl.load(p + index[None, :]).to(tl.bfloat16)
        v = tl.load(PREFIX + index[:, None] * 576 + cols[None, :])
        acc = tl.dot(w, v, acc)
    if DUAL:
        tl.static_assert(M == 16)
        for j in tl.static_range(0, 128, 32):
            idx = j + tl.arange(0, 32)
            slot = tl.maximum(0, START + y - 127 + idx)
            if RING:
                slot = slot % RING
            w = tl.load(p + LENGTH + idx[None, :]).to(tl.bfloat16)
            v = tl.load(CUR + slot[:, None] * 576 + cols[None, :])
            acc = tl.dot(w, v, acc)
    tl.store(OUT + heads[:, None] * 512 + cols[None, :], acc)


def tiled_mla(q, prefix, current, indices, start):
    """TP4 prefill on full 512-row tiles. Retain the exact eager softmax width.

    The first four tiles share contiguous prefix rows across queries. They
    never materialize a batch of copies of the values or an expanded window.
    A 512-row chunk starting at 1536 still normalizes over 2048 + window
    columns for every row, including the masked future columns.
    """
    if indices is not None:
        return prefill_mla(q, prefix, current, indices, start)
    if q.shape != (512, 16, 576) or type(start) is not int or start not in range(0, 2048, 512):
        raise ValueError("Expected a full dense TP4 tile starting at 0, 512, 1024 or 1536")
    if not q.is_cuda or len(prefix) < start + 512:
        raise ValueError("Expected CUDA queries and sufficient initialized prefix rows")
    for t in (q, prefix, current):
        if t is not None and (t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous()):
            raise ValueError("Expected contiguous BF16 tensors on one device")
    dual = current is not None
    cur = current if dual else prefix
    if prefix.shape != (len(prefix), 576) or cur.shape != (len(cur), 576):
        raise ValueError("Expected 576-column compressed KV")
    ring = len(cur) if len(cur) < len(prefix) else 0
    if dual and len(cur) < 512 + min(127, start):
        raise ValueError("Insufficient current bank history")
    length = start + 512
    stride = length + (128 if dual else 0)
    rows = 128 if start == 0 else 64
    heads = 16 if dual else 64
    out = q.new_empty(512, 16, 512)
    scores = torch.empty((rows, 16, stride), dtype=torch.float32, device=q.device)
    for lo in range(0, 512, rows):
        cursor = start + lo
        _dense_score[(length // 64, rows // 8)](
            q[lo:], prefix, cursor, scores, stride, 128, 64, num_warps=8, num_stages=3
        )
        if dual:
            _dense_window[(2, rows)](q[lo:], cur, cursor, scores, stride, ring, num_warps=8, num_stages=1)
        torch.softmax(scores, dim=-1, out=scores)
        _dense_values[(4, rows * 16 // heads)](
            scores,
            prefix,
            cur,
            cursor,
            out[lo:],
            length,
            stride,
            heads,
            ring,
            dual,
            num_warps=4,
            num_stages=2 if dual else 3,
        )
    return out
