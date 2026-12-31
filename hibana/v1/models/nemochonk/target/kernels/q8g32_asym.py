"""BF16 matrices as unsigned codes in groups of 32 with their own scale and minimum (csrc/q8g32_asym.cu).

8-bit copies serve the recurrent and expert projections, a GPTQ 5-bit copy the widest one, and a searched 4-bit copy the
drafter's, for up to MAX_ROWS (8-bit) or SMALL_ROWS (5- and 4-bit) rows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import torch

from hibana.v1.models.nemochonk.target.kernels import load

GROUP = 32
MAX_ROWS = 16
SMALL_ROWS = 8


@cache
def module():
    return load("q8g32_asym")


# Range shrink factors searched per group for 4-bit: each end of the group range is pulled toward its midpoint.
_SHRINK4 = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
_CHUNK_ELEMS4 = 1 << 20  # ~4 MiB of fp32 a work tensor: stays in the cache


def _codes4(wf: torch.Tensor, s: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round to 4-bit codes for FP16-valued (scale, min) and return (codes [R,G,32] fp32, squared error [R,G,1])."""
    q = torch.round((wf - z) / s).clamp_(0.0, 15.0)
    err = ((q * s + z - wf) ** 2).sum(-1, keepdim=True)
    return q, err


def _sz4_from_range(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale (hi-lo)/15 and min lo, both rounded to FP16 (1e-7 floor keeps the FP16 scale nonzero)."""
    s = ((hi - lo) / 15.0).clamp_min(1e-7).half().float()
    z = lo.half().float()
    return s, z


def _search4_chunk(wf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group 4-bit fit for wf [R,G,32] fp32. Returns (codes fp32 [R,G,32], scale [R,G,1], min [R,G,1])."""
    mn = wf.amin(-1, keepdim=True)
    mx = wf.amax(-1, keepdim=True)
    mid = 0.5 * (mn + mx)
    half = 0.5 * (mx - mn)
    best_q = best_s = best_z = best_err = None
    for fl in _SHRINK4:
        for fh in _SHRINK4:
            s, z = _sz4_from_range(mid - fl * half, mid + fh * half)
            q, err = _codes4(wf, s, z)
            if best_err is None:
                best_q, best_s, best_z, best_err = q, s, z, err
            else:
                better = err < best_err
                best_q = torch.where(better, q, best_q)
                best_s = torch.where(better, s, best_s)
                best_z = torch.where(better, z, best_z)
                best_err = torch.where(better, err, best_err)
    # One least-squares refit of (scale, min) given the chosen codes; keep it per group only if the error drops.
    n = wf.shape[-1]
    sq = best_q.sum(-1, keepdim=True)
    sqq = (best_q * best_q).sum(-1, keepdim=True)
    sw = wf.sum(-1, keepdim=True)
    sqw = (best_q * wf).sum(-1, keepdim=True)
    den = n * sqq - sq * sq
    ok = den > 0
    s_ls = (n * sqw - sq * sw) / torch.where(ok, den, torch.ones_like(den))
    z_ls = (sw - s_ls * sq) / n
    ok = ok & (s_ls > 0)
    s_r = s_ls.clamp_min(1e-7).half().float()
    z_r = z_ls.half().float()
    s_r = torch.where(ok, s_r, best_s)
    z_r = torch.where(ok, z_r, best_z)
    q_r, err_r = _codes4(wf, s_r, z_r)
    keep = ok & (err_r < best_err)
    best_q = torch.where(keep, q_r, best_q)
    best_s = torch.where(keep, s_r, best_s)
    best_z = torch.where(keep, z_r, best_z)
    return best_q, best_s, best_z


def _iter4(weight: torch.Tensor):
    """Yield (r0, r1, codes uint8 [r1-r0, K], sz half [r1-r0, K/32, 2]) over row chunks of a BF16 [N, K] weight."""
    n, k = weight.shape
    g = k // GROUP
    rows = max(1, _CHUNK_ELEMS4 // k)
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        wf = weight[r0:r1].float().view(r1 - r0, g, GROUP)
        q, s, z = _search4_chunk(wf)
        codes = q.to(torch.uint8).reshape(r1 - r0, k).contiguous()
        sz = torch.cat([s, z], dim=-1).half().contiguous()
        yield r0, r1, codes, sz


def pack4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed-4 bytes [N, K/2] and half2 (scale, min) [N, K/32, 2]."""
    n, k = weight.shape
    p4 = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
    sz = torch.empty((n, k // GROUP, 2), dtype=torch.float16, device=weight.device)
    for r0, r1, c, s in _iter4(weight):
        p4[r0:r1] = c[:, 0::2] | (c[:, 1::2] << 4)
        sz[r0:r1] = s
    return p4, sz


@dataclass
class Q8G32Asym:
    codes: torch.Tensor  # uint8 [N - exact, K]
    ranges: torch.Tensor  # float16 [N - exact, K / 32, 2]: scale, minimum
    exact: torch.Tensor | None  # the last rows, BF16
    five_bit: tuple[torch.Tensor, torch.Tensor] | None = None  # packed codes [N - exact, 5K / 8] and their ranges

    @property
    def bytes(self) -> int:
        parts = (self.codes, self.ranges, *(() if self.exact is None else (self.exact,)), *(self.five_bit or ()))
        return sum(t.numel() * t.element_size() for t in parts)


def pack(weight: torch.Tensor, exact_rows: int = 0, five_bit: tuple[torch.Tensor, torch.Tensor] | None = None) -> Q8G32Asym:
    n, k = weight.shape
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or k % GROUP:
        raise ValueError(f"packs CUDA BF16 [N, K] with K a multiple of {GROUP}")
    if five_bit is not None and not exact_rows:
        raise ValueError("the 5-bit product takes a matrix with BF16 rows at its end")
    main = n - exact_rows
    codes, ranges = module().pack_q8g32_asym(weight[:main].contiguous())
    return Q8G32Asym(codes, ranges, weight[main:].contiguous() if exact_rows else None, five_bit)


def gemv(x: torch.Tensor, w: Q8G32Asym) -> torch.Tensor:
    x = x.contiguous()
    if w.five_bit is not None and x.shape[0] <= SMALL_ROWS:
        return module().q8g32_packed5_gemv_with_bf16_tail(x, *w.five_bit, w.exact)
    if w.exact is not None:
        return module().q8g32_asym_gemv_with_bf16_tail(x, w.codes, w.ranges, w.exact)
    return module().q8g32_asym_gemv(x, w.codes, w.ranges)


def gemv4(x: torch.Tensor, codes: torch.Tensor, ranges: torch.Tensor) -> torch.Tensor:
    return module().q8g32_packed4_gemv(x.contiguous(), codes, ranges)


def gemv4_relu2(x: torch.Tensor, codes: torch.Tensor, ranges: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """`gemv4`, then the clamped squared ReLU."""
    return module().q8g32_packed4_gemv_relu2(x.contiguous(), codes, ranges, float(clamp_scale))
