"""Share sparse query-key products across two neighboring TP4 queries."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

_SOURCE = Path(__file__).with_name("csrc") / "pair_keys.cu"


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("Paired sparse attention requires GB10")
    rev = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    return load(
        name=f"glm54_pair_keys_{abi_tag()}_{rev}_sm121",
        sources=sources([_SOURCE]),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_121,code=sm_121"],
    )


@triton.jit
def _one(Q, BANK, heads, keys):
    acc = tl.full((16, 128), 0.0, tl.float32)
    for off in tl.static_range(0, 512, 128):
        d = off + tl.arange(0, 128)
        q = tl.load(Q + heads[:, None] * 576 + d[None, :])
        k = tl.load(BANK + keys[:, None] * 576 + d[None, :])
        acc = tl.dot(q, tl.trans(k), acc)
    d = 512 + tl.arange(0, 64)
    q = tl.load(Q + heads[:, None] * 576 + d[None, :])
    k = tl.load(BANK + keys[:, None] * 576 + d[None, :])
    return tl.dot(q, tl.trans(k), acc)


@triton.jit(do_not_specialize_on_alignment=["START"])
def _scores(
    Q, PREFIX, INDICES, PACKED, LENGTHS, OUT, START, STRIDE: tl.constexpr, SPLIT: tl.constexpr = False
):
    pair = tl.program_id(1)
    base = tl.program_id(0) * 128
    cols = tl.arange(0, 128)
    end = tl.load(LENGTHS + pair)
    # For weak overlap two independent 16-head products cost less than
    # 32 heads across all first-row keys. The merge also routes noncanonical
    # inputs through this branch, leaving PACKED unread in those cases.
    if end > 3200:
        which = base // 2048
        row = pair * 2 + which
        h = row * 16 + tl.arange(0, 16)
        key = tl.load(INDICES + pair * 4096 + base + cols).to(tl.int32)
        valid = (key >= 0) & (key <= START + row)
        vals = _one(Q, PREFIX, h, tl.where(valid, key, 0))
        result = tl.where(valid[None, :], vals * 0.0625, -float("inf"))
        tl.store(OUT + h[:, None] * STRIDE + (base % 2048) + cols[None, :], result)
        return
    if base >= end:
        return
    columns = base + cols
    if SPLIT and base < 2048:
        entries = tl.load(PACKED + pair * 4096 + base + cols)
    else:
        entries = tl.load(PACKED + pair * 4096 + columns, mask=columns < end, other=0)
    keys = entries & 65535
    rank = (entries >> 16) - 1
    if base >= 2048:
        h = 32 * pair + 16 + tl.arange(0, 16)
        tail = _one(Q, PREFIX, h, keys)
        values = tail * 0.0625
        tl.store(OUT + h[:, None] * STRIDE + rank[None, :], values, mask=rank[None, :] >= 0)
        return
    # All first-row keys have a fixed, contiguous column. Common keys
    # produce 32 scores from one indirect read of their compressed state.
    heads = 32 * pair + tl.arange(0, 32)
    acc = tl.full((32, 128), 0.0, tl.float32)
    for off in tl.static_range(0, 576, 64):
        d = off + tl.arange(0, 64)
        q = tl.load(Q + heads[:, None] * 576 + d[None, :])
        k = tl.load(PREFIX + keys[:, None] * 576 + d[None, :])
        acc = tl.dot(q, tl.trans(k), acc)
    if SPLIT:
        # Only the second row needs a mask and an indirect column.
        # Add base before cols so Triton preserves the contiguous store.
        first, second = tl.split(tl.permute(tl.reshape(acc * 0.0625, (2, 16, 128)), (1, 2, 0)))
        h = 32 * pair + tl.arange(0, 16)
        tl.store(OUT + h[:, None] * STRIDE + base + cols[None, :], first)
        tl.store(OUT + (h[:, None] + 16) * STRIDE + rank[None, :], second, mask=rank[None, :] >= 0)
        return
    slots = tl.where((heads[:, None] & 16) == 0, columns[None, :], rank[None, :])
    logits = acc * 0.0625
    tl.store(OUT + heads[:, None] * STRIDE + slots, logits, mask=slots >= 0)


def scores(q, prefix, current, start, indices, packed, lengths, ring, out):
    from hibana.v1.models.glm54.target.kernels.mla_prefill import _dense_window

    mode = os.environ.get("GLM54_PREFILL_SCORES", "triton")
    if mode not in ("triton", "split-shift"):
        raise ValueError("Expected GLM54_PREFILL_SCORES=triton or split-shift")
    split = mode == "split-shift"
    stride = out.shape[-1]
    _scores[(32, len(out) // 2)](
        q, prefix, indices, packed, lengths, out, start, stride, split, num_warps=4, num_stages=1
    )

    if stride > 2048:
        if split and module().window(q, current, start, ring, out):
            return
        _dense_window[(2, len(out))](q, current, start, out, stride, ring, num_warps=8, num_stages=1)
