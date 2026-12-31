"""Reference single-request GLM-5.4 compressed MLA and paired-cycle DSA.

Positions are absolute. A verifier rollback only changes the next write position.
The cycle-0 and cycle-1 values at the same position are distinct entries in the
joint softmax. See sglang/srt/layers/attention/dsa/dsa_loop.py.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import torch.nn.functional as F

from hibana.v1.models.glm54.target.indexer import Indexer
from hibana.v1.models.glm54.target.replay import Position
from hibana.v1.models.glm54.target.window import allocate_current, write_current

H, HEADS, NOPE, ROPE, VALUE, LATENT = 6144, 64, 192, 64, 256, 512
WINDOW, TOPK = 128, 2048
SCALE = (NOPE + ROPE) ** -0.5
EPS = 1e-5
_ELEMENTWISE = os.environ.get("GLM54_ELEMENTWISE", "eager")
_PREFILL = os.environ.get("GLM54_PREFILL", "default")
if _PREFILL not in ("default", "ordered", "tiled", "paired", "ptx"):
    raise ValueError("Expected GLM54_PREFILL=default, ordered, tiled, paired or ptx")
if _ELEMENTWISE not in {"eager", "pack", "triton"}:
    raise ValueError("Expected GLM54_ELEMENTWISE=eager, pack or triton")


def rmsnorm(x, weight):
    if _ELEMENTWISE == "triton" and x.is_cuda:
        from hibana.v1.models.glm54.target.kernels.elementwise import rms

        return rms(x, weight)
    # Match the target's fp32 reduction and weight application.
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), EPS).to(x.dtype)


@lru_cache(maxsize=4)
def tables(capacity, device):
    position = torch.arange(capacity, dtype=torch.int32, device=device)
    exponent = torch.arange(0, ROPE, 2, device=device, dtype=torch.float32) / ROPE
    angles = torch.outer(position.float(), 1.0 / (8_000_000.0**exponent))
    window = torch.arange(1 - WINDOW, 1, dtype=torch.int32, device=device)
    return position, angles.cos()[:, None], angles.sin()[:, None], window


def rotate(x, cos, sin):
    """Interleaved text RoPE with all three MRoPE coordinates equal."""
    a, b = x[..., ::2].float(), x[..., 1::2].float()
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)


def pack_mla(base, pos, cos, sin):
    if _ELEMENTWISE in ("pack", "triton") and base.is_cuda:
        from hibana.v1.models.glm54.target.kernels.elementwise import pack

        return pack(base, pos, cos, sin)
    return torch.cat((base, rotate(pos, cos, sin)), -1)


def _product(q, k):
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        return torch.bmm(q, k.transpose(1, 2), out_dtype=torch.float32)
    return torch.bmm(q.float(), k.float().transpose(1, 2))


def attend(q, prefix, current, indices, start, *, block=32):
    """Return per-head compressed values [N,64,512] using one joint softmax.

    Chunk the gathered KV by query rows. Dense prefill does not need per-row
    copies of the shared bank. The indexer already masks all future positions.
    """
    n, heads, dim = q.shape
    stop = start + n
    dynamic = isinstance(start, torch.Tensor)
    if indices is None and (dynamic or stop > TOPK):
        raise ValueError("Missing sparse indices above the dense prefix")
    if indices is not None and indices.shape != (n, TOPK):
        raise ValueError(f"Bad index shape {indices.shape}")
    pos, _, _, offsets = tables(len(prefix), q.device)
    out = q.new_empty(n, heads, LATENT)
    for lo in range(0, n, block):
        hi = min(lo + block, n)
        rows = pos[lo:hi, None] + start if dynamic else pos[start + lo : start + hi, None]
        query = q[lo:hi]
        if indices is None:
            k = prefix[None, :stop].expand(hi - lo, -1, -1)
            valid = pos[None, :stop] <= rows
        else:
            ids = indices[lo:hi]
            k = prefix.index_select(0, ids.clamp_min(0).flatten()).view(hi - lo, -1, dim)
            valid = (ids >= 0) & (ids <= rows)
        logits = _product(query, k)
        if current is not None:
            ids = rows + offsets
            slots = ids.clamp_min(0)
            if len(current) < len(prefix):
                slots.remainder_(len(current))
            other = current.index_select(0, slots.flatten()).view(hi - lo, WINDOW, dim)
            logits = torch.cat((logits, _product(query, other)), -1)
            valid = torch.cat((valid, ids >= 0), -1)
        logits.mul_(SCALE).masked_fill_(~valid[:, None, :], -torch.inf)
        probs = logits.softmax(-1).to(q.dtype)
        if current is None:
            values = k[..., :LATENT]
        else:
            values = torch.cat((k[..., :LATENT], other[..., :LATENT]), 1)
        torch.bmm(probs, values, out=out[lo:hi])
    return out


def mla_backend():
    name = os.environ.get("GLM54_MLA", "eager")
    if name not in {"eager", "split", "split-all", "ordered", "consistent", "consistent-window"}:
        raise ValueError(f"Unsupported GLM54_MLA={name}")
    return name


def run_mla(backend, q, prefix, current, indices, start):
    replay = isinstance(start, Position)
    cursor = start.cursor if replay else start
    fn = attend
    if _PREFILL in ("ordered", "tiled", "paired", "ptx") and q.is_cuda and q.shape[1] == 16 and len(q) > 8:
        full_tile = len(q) == 512 and type(start) is int
        dense_tile = _PREFILL != "ordered" and full_tile and start in range(0, TOPK, 512)
        if _PREFILL == "ptx" and not replay and (indices is not None or dense_tile):
            if dense_tile and indices is None:
                from hibana.v1.models.glm54.target.kernels.mla_prefill import tiled_mla

                return tiled_mla(q, prefix, current, indices, cursor)
            if indices is not None:
                from hibana.v1.models.glm54.target.kernels.mla_prefill_ptx import prefill_mla_ptx

                return prefill_mla_ptx(q, prefix, current, indices, cursor)
        if len(q) <= 512 and (indices is not None or dense_tile):
            from hibana.v1.models.glm54.target.kernels.mla_prefill import prefill_mla, tiled_mla

            if dense_tile and indices is None:
                return tiled_mla(q, prefix, current, indices, cursor)
            paired = _PREFILL == "paired" and full_tile and TOPK <= start <= 17408 - 512
            return prefill_mla(q, prefix, current, indices, cursor, paired=paired)
    if backend in ("consistent", "consistent-window") and q.shape[1] == 16 and len(q) <= 8:
        # Use the same tile geometry and 2048-key padded softmax at all
        # verification widths. The device cursor masks invalid dense keys.
        from hibana.v1.models.glm54.target.kernels.mla_ordered import ordered_mla

        return ordered_mla(
            q,
            prefix,
            current,
            indices,
            cursor,
            fixed_window=True,
            trim_dense=True,
            fuse_window=backend == "consistent-window",
        )
    elif backend == "ordered" and indices is not None:
        # The pinned GB10 cuBLAS kernel accumulates in increasing K order
        # for TP4 verifier batches of 6-8. Keep its original BMM elsewhere.
        if q.shape[1] == 16 and 6 <= len(q) <= 8:
            from hibana.v1.models.glm54.target.kernels.mla_ordered import ordered_mla

            fn = ordered_mla
    elif replay or backend == "split-all" or (backend == "split" and indices is not None and len(q) <= 8):
        from hibana.v1.models.glm54.target.kernels.mla import split_mla

        fn = split_mla
    return fn(q, prefix, current, indices, cursor)


class Attention:
    def __init__(self, weights, capacity, *, loop=False):
        self.backend = mla_backend()
        self.wqa, self.wqb = weights["q_a_proj.weight"], weights["q_b_proj.weight"]
        self.qnorm = weights["q_a_layernorm.weight"]
        self.wkv = weights["kv_a_proj_with_mqa.weight"]
        self.knorm = weights["kv_a_layernorm.weight"]
        kvb = weights["kv_b_proj.weight"].view(HEADS, NOPE + VALUE, LATENT)
        self.wkc, self.wvc = kvb.split((NOPE, VALUE), dim=1)
        self.wo = weights["o_proj.weight"]
        iw = {k.removeprefix("indexer."): v for k, v in weights.items() if k.startswith("indexer.")}
        self.indexer = Indexer(iw, capacity) if iw else None
        self.prefix = self.wqa.new_empty(capacity, LATENT + ROPE)
        self.current = allocate_current(self.prefix) if loop else None
        _, self.cos, self.sin, _ = tables(capacity, self.wqa.device)

    def project(self, x, start):
        n = len(x)
        if isinstance(start, Position):
            cos = self.cos.index_select(0, start.positions)
            sin = self.sin.index_select(0, start.positions)
        else:
            cos, sin = self.cos[start : start + n], self.sin[start : start + n]
        q_norm = rmsnorm(F.linear(x, self.wqa), self.qnorm)
        q = F.linear(q_norm, self.wqb).view(n, HEADS, NOPE + ROPE)
        q_base, q_pos = q.split((NOPE, ROPE), dim=-1)
        query = torch.bmm(q_base.transpose(0, 1), self.wkc).transpose(0, 1)
        query = pack_mla(query, q_pos, cos, sin)
        latent, k_pos = F.linear(x, self.wkv).split((LATENT, ROPE), dim=-1)
        kv = pack_mla(rmsnorm(latent, self.knorm)[:, None], k_pos[:, None], cos, sin)[:, 0]
        return query, kv, q_norm

    def __call__(self, x, start, indices=None, *, cycle=0):
        q, kv, q_norm = self.project(x, start)
        bank = self.current if cycle else self.prefix
        if bank is None:
            raise ValueError("Only recurrent layers have a second KV bank")
        replay = isinstance(start, Position)
        if cycle and len(bank) < len(self.prefix):
            write_current(bank, kv, start)
        elif replay:
            bank.index_copy_(0, start.positions, kv)
        else:
            bank[start : start + len(x)].copy_(kv)
        if self.indexer is not None and not cycle:
            if replay:
                indices = self.indexer.forward_replay(
                    x, q_norm, start.cursor, sparse=start.sparse, limit=start.limit
                )
            else:
                indices = self.indexer.forward(x, q_norm, start)
        context = run_mla(self.backend, q, self.prefix, self.current if cycle else None, indices, start)
        values = torch.bmm(context.transpose(0, 1), self.wvc.transpose(1, 2)).transpose(0, 1)
        return F.linear(values.reshape(len(x), HEADS * VALUE), self.wo), indices
