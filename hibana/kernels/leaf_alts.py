# SPDX-License-Identifier: Apache-2.0
"""Sibling leaves for a sampled verification (HIBANA_LEAF_ALTS): the alternatives to drafted token 1, and the promotion
of an accepted one into row 1.

`draw` picks L tokens from the drafter's law at step 0 (q[:, 0] on its W candidates) without the drafted token and
without replacement: the top L of log q + Gumbel noise (Philox at the request's (seed, offset + w)), the order in which
SpecTr / Sequoia recursive rejection tests them (kernels/sampled_verify.verify_leaves). Fewer than L candidates with
mass left: the extra leaves repeat the drafted token, whose remaining mass is 0, so the verify never accepts them.

`promote` (csrc/leaf_promote.cu): when leaf l was accepted, every per-row value the commit and the feedback read from
row 1 is copied from the leaf's row (s + l) or the leaf's KV page, in one launch that exits at once without a leaf.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

ALT_OFFSET = 48  # legacy position-one draws, kept for tests of the T201 layout
SEED_XOR_POS1 = 0x4C45414631313131  # disjoint Philox keys for position-one leaf draws
SEED_XOR_POS2 = 0x4C45414632323232  # disjoint Philox keys for position-two leaf draws
DRAW_STRIDE = 32  # leaf draws never overlap the draft/verify stream's ROUND_STRIDE = 64 offsets


@triton.jit(do_not_specialize=["QS0", "SS0", "YS0"])
def _draw(q, support, drafts, rng, out, QS0, SS0, YS0, W, L: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    w = tl.arange(0, BLOCK_W)
    in_w = w < W
    qw = tl.load(q + row * QS0 + w, in_w, 0.0)
    sw = tl.load(support + row * SS0 + w, in_w, -2)
    y = tl.load(drafts + row * YS0)
    seed = tl.load(rng + row * 2)
    offset = tl.load(rng + row * 2 + 1).to(tl.int32)
    u = tl.rand(seed, offset + w)
    u = tl.minimum(tl.maximum(u, 1e-12), 1.0 - 1e-7)
    key = tl.log(tl.maximum(qw, 1e-38)) - tl.log(-tl.log(u))
    key = tl.where(in_w & (qw > 0) & (sw != y), key, float('-inf'))
    for l in tl.static_range(L):
        best = tl.max(key, 0)
        at = tl.min(tl.where(key == best, w, BLOCK_W), 0)
        token = tl.sum(tl.where(w == at, sw, 0), 0)
        token = tl.where(best > float('-inf'), token, y)
        tl.store(out + row * L + l, token)
        key = tl.where(w == at, float('-inf'), key)


def draw(q0: torch.Tensor, support0: torch.Tensor, drafts0: torch.Tensor, rng: torch.Tensor, leaves: int,
         out: torch.Tensor | None = None) -> torch.Tensor:
    """q0 float32 [B, W] (row strided), support0 int64 [B, W], drafts0 int64 [B] (drafted token 1), rng int64 [B, 2]
    (seed, offset of the round's leaf draws); returns int64 [B, leaves]."""
    b, w = q0.shape
    if out is None:
        out = torch.empty((b, leaves), dtype=torch.int64, device=q0.device)
    _draw[(b,)](q0, support0, drafts0, rng, out, q0.stride(0), support0.stride(0), drafts0.stride(0), w, leaves,
                triton.next_power_of_2(w), num_warps=1)
    return out


@triton.jit(do_not_specialize=["seed1", "seed2", "offset", "QS1", "SS1", "YS0"])
def _draw_pos12(q, support, drafts, seed1, seed2, offset, out, QS1, SS1, YS0, W,
                L1: tl.constexpr, L2: tl.constexpr, BLOCK_W: tl.constexpr):
    pos = tl.program_id(0)
    w = tl.arange(0, BLOCK_W)
    in_w = w < W
    qw = tl.load(q + pos * QS1 + w, in_w, 0.0)
    sw = tl.load(support + pos * SS1 + w, in_w, -2)
    y = tl.load(drafts + pos * YS0)
    seed = tl.where(pos == 0, seed1, seed2)
    u = tl.rand(seed, offset + w)
    u = tl.minimum(tl.maximum(u, 1e-12), 1.0 - 1e-7)
    key = tl.log(tl.maximum(qw, 1e-38)) - tl.log(-tl.log(u))
    key = tl.where(in_w & (qw > 0) & (sw != y), key, float('-inf'))
    leaves = tl.where(pos == 0, L1, L2)
    start = tl.where(pos == 0, 0, L1)
    for l in tl.static_range(L1 + L2):
        best = tl.max(key, 0)
        at = tl.min(tl.where(key == best, w, BLOCK_W), 0)
        token = tl.sum(tl.where(w == at, sw, 0), 0)
        token = tl.where(best > float('-inf'), token, y)
        tl.store(out + start + l, token, mask=l < leaves)
        key = tl.where(w == at, float('-inf'), key)


def draw_pos12(probs: torch.Tensor, support: torch.Tensor, tokens: torch.Tensor, rng_seed: int, spec_rounds: int,
               l1: int, l2: int, out: torch.Tensor) -> torch.Tensor:
    """One launch for the position-one and position-two draws of batch one. probs/support [1, 2, W] (row strided),
    tokens [1, k], out int64 [1, l1 + l2]; exactly the two independent `draw` calls' tokens."""
    if probs.shape[0] != 1 or tokens.shape[0] != 1 or out.shape != (1, l1 + l2):
        raise ValueError("draw_pos12 is the batch-one leaf draw")
    w = probs.shape[-1]
    mask = (1 << 63) - 1
    seed1 = (int(rng_seed) ^ SEED_XOR_POS1) & mask
    seed2 = (int(rng_seed) ^ SEED_XOR_POS2) & mask
    offset = DRAW_STRIDE * int(spec_rounds)
    qs1 = probs.stride(-2) if l2 else 0
    ss1 = support.stride(-2) if l2 else 0
    ys = tokens.stride(-1) if l2 else 0
    _draw_pos12[(2,)](probs, support, tokens, seed1, seed2, offset, out.view(-1),
                      qs1, ss1, ys, w, l1, l2, triton.next_power_of_2(w), num_warps=1)
    return out


def reference(q0, support0, drafts0, u, leaves):
    """The same draw from given uniforms u [B, W] (tests)."""
    u = u.clamp(1e-12, 1 - 1e-7)
    key = torch.log(q0.clamp_min(1e-38)) - torch.log(-torch.log(u))
    key = torch.where((q0 > 0) & (support0 != drafts0[:, None]), key, torch.full_like(key, float('-inf')))
    vals, idx = key.topk(leaves, dim=1)
    toks = support0.gather(1, idx)
    return torch.where(vals > float('-inf'), toks, drafts0[:, None].expand_as(toks))


_SRC = Path(__file__).resolve().parent / "csrc" / "leaf_promote.cu"


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_leaf_promote_{revision}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


ROW, PAGE = 0, 1  # an entry's row index: a verify row (s + l -> 1), or that row's KV page (pages[s + l] -> pages[1])


class Promotion:
    """The copy table of one verify graph: entries (tensor, row dim, kind). Each entry copies, for every index of the
    other dims, the slice at index src to dst along `dim` (bytes; the slice need not be contiguous beyond its last
    contiguous run: the outer dims are walked with their strides)."""

    def __init__(self, device):
        self.device = device
        self._entries: list[tuple[torch.Tensor, int, int, int]] = []
        self.table: torch.Tensor | None = None
        self.epoch: torch.Tensor | None = None  # a two-half ring's fc_epoch

    def add(self, t: torch.Tensor, dim: int, kind: int = ROW, half: int = 0) -> None:
        """half: the element pitch of a two-half ring's halves (t is half 0; the verify wrote half (epoch + 1) & 1)."""
        self._entries.append((t, dim % t.dim(), kind, half * t.element_size()))

    def build(self) -> None:
        rows = []
        for t, dim, kind, half in self._entries:
            es = t.element_size()
            # the contiguous run after the row dim: trailing dims whose strides are packed
            run, inner = es, t.dim()
            for d in range(t.dim() - 1, dim, -1):
                if t.stride(d) * es != run:
                    break
                run *= t.shape[d]
                inner = d
            outer = [(t.shape[d], t.stride(d) * es) for d in range(t.dim()) if d != dim and d < inner]
            outer = [o for o in outer if o[0] > 1]
            if len(outer) > 3:
                raise ValueError(f"leaf promotion: {t.shape} has more than three outer dims")
            outer = outer + [(1, 0)] * (3 - len(outer))
            rows.append([t.data_ptr(), t.stride(dim) * es, run, kind,
                         outer[0][0], outer[0][1], outer[1][0], outer[1][1], outer[2][0], outer[2][1], half])
        self.table = torch.tensor(rows, dtype=torch.int64, device=self.device)
        self.bytes = sum(r[2] * r[4] * r[6] * r[8] for r in rows)

    def run(self, leaf: torch.Tensor, s: int, pages: torch.Tensor, leaves1: int) -> None:
        """leaf int64 [1] (-1: none), s the main rows, pages int32 [rows], leaves1 the position-one leaf count."""
        module().leaf_promote(self.table, leaf, int(s), pages, self.epoch, int(leaves1))
