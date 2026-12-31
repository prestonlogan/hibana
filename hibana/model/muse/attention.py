# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's gated attention: sliding-window layers with RoPE, full layers without positions.

Every row reads its keys from the pages it was written to, in prefill as in decode: the model was trained with its full
layers' K/V rounded to NVFP4, the query's own token included.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner, host_indptr
from hibana.kernels.inkling_attention import attention as window_attention
from hibana.kernels.muse import gated
from hibana.kernels.qk_norm_rope import norm_rope
from hibana.model.muse import config as c
from hibana.model.muse.linear import PackedLinear

Q = c.NUM_ATTENTION_HEADS * c.HEAD_DIM
KV = c.NUM_KV_HEADS * c.HEAD_DIM
SCALE = c.QK_SCALE * c.HEAD_DIM ** -0.5
WINDOW_STEPS = 4  # rows of a sequence one program of the window kernel takes: 64 packed rows of 16 query heads


class PackedRows:
    """Packed sequences of their own lengths as the window kernel takes them: programs of WINDOW_STEPS rows, a sequence's
    last one filled up with copies of its last row. The rows and sequences fix the number of programs, so a CUDA graph
    holds any split of them; the programs a split leaves over repeat the last sequence's last row."""

    def __init__(self, offsets: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor, kv_indptr: torch.Tensor):
        """offsets [B + 1]: each sequence's rows; seq, pos [R]: each row's sequence and place in it; kv_indptr [B + 1]:
        each sequence's keys, its own rows' last."""
        lengths = offsets.diff()
        ends = ((lengths + WINDOW_STEPS - 1) // WINDOW_STEPS).cumsum(0)  # each sequence's programs, up to and including it
        starts = torch.nn.functional.pad(ends[:-1], (1, 0))
        programs = (seq.shape[0] + (WINDOW_STEPS - 1) * lengths.shape[0]) // WINDOW_STEPS
        program = torch.arange(programs, device=seq.device)
        owner = torch.searchsorted(ends, program, right=True).clamp(max=lengths.shape[0] - 1)
        place = ((program - starts[owner])[:, None] * WINDOW_STEPS + torch.arange(WINDOW_STEPS, device=seq.device)).view(-1)
        owner = owner.repeat_interleave(WINDOW_STEPS, output_size=programs * WINDOW_STEPS)
        self.rows = offsets[owner] + torch.minimum(place, lengths[owner] - 1)  # the packed row in each program's place
        self.cells = starts[seq] * WINDOW_STEPS + pos  # where each packed row's output lands
        self.row_len = (kv_indptr.diff() - lengths)[seq] + pos + 1  # the keys each row sees
        self.ends = torch.stack((self.row_len[offsets[:-1]], self.row_len[offsets[1:] - 1]), 1).view(-1)  # first, last row's
        self.program_starts, self.program_len = kv_indptr[owner[::WINDOW_STEPS]], self.row_len[self.rows]


@dataclass
class Layout:
    """Where a forward's rows find their K/V. `full` and `local` are planned FlashInfer wrappers (a prefill's both; in
    decode and verification the engine's for the full layers), `index` the window kernel's page lists."""
    full: object = None
    local: object = None
    index: tuple[torch.Tensor, torch.Tensor] | None = None
    row_len: torch.Tensor | None = None
    steps: int = 1
    pages: torch.Tensor | None = None
    window_pages: torch.Tensor | None = None
    packed: PackedRows | None = None  # a verification of sequences of their own lengths


class PrefillPlans:
    """A prefill's two FlashInfer plans: each sequence's rows against all of its pages, and against its window's."""

    def __init__(self, device: torch.device):
        import flashinfer
        self.space = [torch.empty(256 * 2**20, dtype=torch.uint8, device=device) for _ in range(2)]
        self.full, self.local = (flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD") for ws in self.space)

    def plan(self, kv_pool, counts: list[int], pages: list[torch.Tensor]) -> Layout:
        """`counts` new rows a sequence, at the end of its `pages`."""
        geometry = dict(q_heads=c.NUM_ATTENTION_HEADS, kv_heads=c.NUM_KV_HEADS, head_dim=c.HEAD_DIM, score_scale=c.QK_SCALE)
        sliding = kv_pool.sliding
        near = [sliding.map_pages(p[max(0, p.shape[0] - n - c.SLIDING_WINDOW + 1):]) for n, p in zip(counts, pages)]
        rows, ones = host_indptr(counts), torch.ones(len(counts), dtype=torch.int32)
        for wrapper, lists, dtype, window in ((self.full, pages, kv_pool.dtype, None),
                                              (self.local, near, sliding.dtype, c.SLIDING_WINDOW - 1)):
            planner = AttentionPlanner(AttentionGeometry(**geometry, kv_dtype=dtype, window_left=window))
            planner.paged_prefill(wrapper, rows, host_indptr([p.shape[0] for p in lists]), torch.cat(lists), ones, causal=True)
        own = torch.cat([p[p.shape[0] - n:] for n, p in zip(counts, pages)])
        return Layout(self.full, self.local, pages=own, window_pages=sliding.map_pages(own))


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int | None) -> torch.Tensor:
    """One sequence's attention over its own rows in FP32 PyTorch (a forward without pools, and the tests' reference)."""
    t, group = q.shape[0], q.shape[1] // k.shape[1]
    k, v = (x.float().repeat_interleave(group, 1).transpose(0, 1) for x in (k, v))
    scores = q.float().transpose(0, 1) @ k.transpose(1, 2) * SCALE
    behind = torch.arange(t, device=q.device)[:, None] - torch.arange(t, device=q.device)[None]
    hidden = behind < 0 if window is None else (behind < 0) | (behind >= window)
    out = torch.softmax(scores.masked_fill(hidden, float("-inf")), -1) @ v
    return out.transpose(0, 1).to(q.dtype)


class Attention:
    tap = None  # the forward's feature dict while this layer's queries are requested (FeatureRequest.queries)
    signal = None  # called (inside the graph too) once a verification forward has this layer's queries and K/V

    def __init__(self, w, prefix: str, index: int, device: torch.device, cos_sin: torch.Tensor):
        self.index, self.local = index, index in c.LOCAL_LAYERS
        # one product: the checkpoint's four projections share their tensor scale
        self.qkvg = PackedLinear.load(w, [f"{prefix}.{name}_proj" for name in ("q", "k", "v", "gate")], device)
        self.o = PackedLinear.load(w, [f"{prefix}.o_proj"], device)
        self.cos_sin = cos_sin  # a full layer's: one row, the identity rotation
        self.unit = torch.zeros(c.HEAD_DIM, dtype=torch.bfloat16, device=device)  # the QK norms have no weight

    def forward(self, x: torch.Tensor, positions: torch.Tensor, layout: Layout | None, kv_pool) -> torch.Tensor:
        t = x.shape[0]
        p = self.qkvg(x)
        at = positions if self.local else torch.zeros_like(positions)
        heads = lambda first, n: p[:, first:first + n * c.HEAD_DIM].view(t, n, c.HEAD_DIM)  # noqa: E731
        q = norm_rope(heads(0, c.NUM_ATTENTION_HEADS), at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS)
        k = norm_rope(heads(Q, c.NUM_KV_HEADS), at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS)
        v = heads(Q + KV, c.NUM_KV_HEADS).contiguous()
        gate = p[:, Q + 2 * KV:]
        if layout is None:
            return self.o(gated(reference(q, k, v, c.SLIDING_WINDOW if self.local else None).reshape(t, Q), gate))
        if self.local:
            pool = kv_pool.sliding
            pool.write(self.index, layout.window_pages, k, v)
            if layout.local is None:
                return self.o(self._window(q, pool.cache(self.index), layout, p))
            attn = layout.local.run(q, pool.cache(self.index))
        else:
            kv_pool.write(self.index, layout.pages, k, v)
            if self.tap is not None:
                (features, verify), self.tap = self.tap, None
                features["queries"] = q.reshape(t, Q)
                if verify and self.signal is not None:
                    self.signal()
            attn = layout.full.run(q, kv_pool.cache(self.index), kv_cache_sf=kv_pool.scales(self.index))
        return self.o(gated(attn.reshape(t, Q), gate))

    def _window(self, q: torch.Tensor, caches, layout: Layout, p: torch.Tensor) -> torch.Tensor:
        """Decode and verification over the window, gated in the kernel. A sequence's rows go WINDOW_STEPS to a program
        (the largest share that divides them): its 2,048 keys are read again for each share, 2 MB a layer against the
        layer's 290 MB of weights."""
        indptr, indices = layout.index
        if layout.packed is not None:
            rows = layout.packed
            return self._scores(q[rows.rows], caches, rows.program_starts, indices, rows.program_len, p[rows.rows, Q + 2 * KV:], 0,
                                WINDOW_STEPS)[rows.cells]
        share = next(n for n in range(WINDOW_STEPS, 0, -1) if layout.steps % n == 0)
        starts = indptr[:-1].repeat_interleave(layout.steps // share)
        return self._scores(q, caches, starts, indices, layout.row_len, p, Q + 2 * KV, share)

    @staticmethod
    def _scores(q, caches, starts, indices, row_len, gate, gate_offset, steps) -> torch.Tensor:
        none = torch.full(q.shape[:2], float("-inf"), dtype=torch.float32, device=q.device)  # no sink
        return window_attention(q, None, None, none, caches, starts, indices, row_len, c.SLIDING_WINDOW, SCALE, gate, gate_offset,
                                steps).reshape(q.shape[0], Q)
