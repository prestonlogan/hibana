"""GLM-5.4 text DSA indexer for one contiguous request on a Spark.

The sparse indexer has its own K projections and cache. Its 128-wide heads
rotate the leading 64 channels. Dense rows still have to write the index K.
"""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F

HEADS, DIM, ROTARY, TOPK = 32, 128, 64, 2048
THETA = 8_000_000
SCORE_BYTES = 128 << 20
VERIFY_ROWS = 8


@lru_cache(maxsize=4)
def _tables(capacity, device):
    # For text all three MRoPE axes use the same absolute position.
    pos = torch.arange(capacity, dtype=torch.int32, device=device)
    exponents = torch.arange(0, ROTARY, 2, dtype=torch.float32, device=device) / ROTARY
    angle = torch.outer(pos.float(), 1.0 / (THETA**exponents))
    h = torch.ones(1, 1, device=device, dtype=torch.float32)
    while h.size(0) < DIM:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return pos, angle.cos(), angle.sin(), h


def _quantize(x):
    """Return exact BF16 expansions of E4M3FN codes and one FP32 scale per row."""
    scale = x.abs().amax(-1).clamp_min_(1e-4).div_(448.0)
    codes = (x * scale.reciprocal().unsqueeze(-1)).clamp_(-448, 448)
    return codes.to(torch.float8_e4m3fn).to(torch.bfloat16), scale


def _project(x, weight):
    # cuBLAS on GB10 can choose different BF16 reduction orders at M=1,2,8.
    # Keep both projections at the verifier's shape during ordinary decode.
    if len(x) < VERIFY_ROWS:
        x = F.pad(x, (0, 0, 0, VERIFY_ROWS - len(x)))
    return F.linear(x.to(weight.dtype), weight)


class Indexer:
    def __init__(self, weights, capacity: int):
        self.wq = weights["wq_b.weight"]
        self.backend = os.environ.get("GLM54_INDEXER", "torch")
        if self.backend not in ("torch", "triton"):
            raise ValueError(f"Unknown GLM54_INDEXER backend {self.backend!r}")
        self.wkg = torch.cat((weights["wk.weight"], weights["weights_proj.weight"]))
        self.norm_weight = weights["k_norm.weight"].float()
        self.norm_bias = weights["k_norm.bias"].float()
        device = self.wq.device
        self.pos, self.cos, self.sin, self.hadamard = _tables(capacity + VERIFY_ROWS - 1, device)
        self.keys = torch.empty(capacity, DIM, dtype=torch.bfloat16, device=device)
        self.scales = torch.empty(capacity, dtype=torch.float32, device=device)

    def _rotate(self, x, start):
        # FP32 adjacent-pair RoPE followed by a normalized Sylvester transform.
        stop = start + x.shape[0]
        cos = self.cos[start:stop, None]
        sin = self.sin[start:stop, None]
        even, odd = x[..., :ROTARY:2], x[..., 1:ROTARY:2]
        pairs = torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
        rotated = torch.cat((pairs.flatten(-2), x[..., ROTARY:]), -1)
        return (rotated @ self.hadamard).mul_(DIM**-0.5)

    def _store_keys(self, x, start):
        if self.backend == "triton" and x.is_cuda:
            from hibana.v1.models.glm54.target.kernels.indexer import store_keys

            return store_keys(self, x, start)
        k, gates = _project(x, self.wkg).split((DIM, HEADS), -1)
        k = F.layer_norm(k.float(), (DIM,), self.norm_weight, self.norm_bias, eps=1e-6)
        # SGLang rounds the fused K path through BF16 before computing its scale.
        k = self._rotate(k[:, None], start)[: len(x), 0].bfloat16().float()
        keys, scales = _quantize(k)
        stop = start + x.shape[0]
        self.keys[start:stop].copy_(keys)
        self.scales[start:stop].copy_(scales)
        return gates[: len(x)]

    def _queries(self, q_norm, gates, start):
        if self.backend == "triton" and q_norm.is_cuda:
            from hibana.v1.models.glm54.target.kernels.indexer import prepare_queries

            return prepare_queries(self, q_norm, gates, start)
        q = _project(q_norm, self.wq).view(-1, HEADS, DIM)
        q, scale = _quantize(self._rotate(q.float(), start)[: len(q_norm)])
        return q, gates.float() * ((HEADS * DIM) ** -0.5) * scale

    def _scores(self, q, weights, start):
        n = q.shape[0]
        stop = start + n
        q2, kt = q.flatten(0, 1), self.keys[:stop].t()
        if q.is_cuda:
            dots = torch.mm(q2, kt, out_dtype=torch.float32)
        else:
            dots = torch.mm(q2.float(), kt.float())
        # Signed gates multiply each head's positive dot product.
        scores = dots.view(n, HEADS, stop).relu_().mul_(weights[..., None]).sum(1)
        scores.mul_(self.scales[:stop])
        if n > 1:
            rows = self.pos[start:stop]
            scores[:, start:].masked_fill_(rows[:, None] < rows[None, :], -torch.inf)
        return scores

    @torch.no_grad()
    def forward_replay(self, x, q_norm, cursor, *, sparse: bool, limit: int):
        """Capture a fixed-shape indexer with a device-resident absolute cursor.

        The caller ensures 0 <= cursor[0] and cursor[0] + n <= limit on
        every replay. Use sparse=True if any replay may exceed TOPK.
        """
        from hibana.v1.models.glm54.target.kernels.indexer import logits, prepare_queries, select, store_keys

        n = len(x)
        if not 0 < n <= limit <= len(self.keys) or len(q_norm) != n:
            raise ValueError("Invalid replay shape or bucket limit")
        if (
            not cursor.is_cuda
            or cursor.dtype != torch.int32
            or cursor.shape != (1,)
            or cursor.device != self.keys.device
        ):
            raise ValueError("Replay cursor must be a single int32 on the indexer GPU")
        gates = store_keys(self, x, cursor)
        if not sparse:
            return None
        if limit <= TOPK:
            cols = torch.arange(TOPK, device=x.device, dtype=torch.int32)
            return torch.where(cols <= self.pos[:n, None] + cursor, cols, -1)
        q, weights = prepare_queries(self, q_norm, gates, cursor)
        scores = logits(q, weights, self.keys, self.scales, cursor, limit=limit)
        return select(scores, cursor=cursor)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, q_norm: torch.Tensor, start: int) -> torch.Tensor | None:
        """Write [start, start+n) and return absolute causal positions or None for dense.

        Rewinding start overwrites rejected speculative rows. No read reaches
        past the current query block, even if a previous call wrote further.
        """
        n = x.shape[0]
        stop = start + n
        if start < 0 or n < 1 or stop > len(self.keys) or q_norm.shape[0] != n:
            raise ValueError(f"Invalid indexer span [{start}, {stop}) for capacity {len(self.keys)}")
        gates = self._store_keys(x, start)
        if stop <= TOPK:
            return None

        dense = max(0, TOPK - start)
        if dense:
            cols = self.pos[:TOPK]
            rows = self.pos[start:TOPK, None]
            prefix = torch.where(cols <= rows, cols, -1)

        q, weights = self._queries(q_norm[dense:], gates[dense:], start + dense)
        if self.backend == "triton" and q.is_cuda:
            from hibana.v1.models.glm54.target.kernels.indexer import logits, select

            scores = logits(q, weights, self.keys, self.scales, start + dense)
            selected = select(scores)
            return torch.cat((prefix, selected)) if dense else selected
        indices = torch.empty(n, TOPK, dtype=torch.int32, device=x.device)
        if dense:
            indices[:dense] = prefix
        # Bound the [rows, heads, context] FP32 intermediate during prefill.
        block = max(1, SCORE_BYTES // (HEADS * stop * 4))
        for i in range(0, len(q), block):
            scores = self._scores(q[i : i + block], weights[i : i + block], start + dense + i)
            # Stable ties pick the earliest absolute position, even when the
            # same row is verified with additional speculative tokens.
            selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :TOPK]
            # Make MLA's reduction order independent of small score changes.
            indices[dense + i : dense + i + len(selected)].copy_(selected.int().sort(dim=-1).values)
        return indices
