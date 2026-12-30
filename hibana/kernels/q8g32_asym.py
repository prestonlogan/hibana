"""Q8G32_asym: asymmetric group-32 UINT8 + half2(scale, zp) decode GEMV/TC-GEMM with optional exact BF16 tail."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "q8g32_asym.cu"
GROUP = 32
MAX_M = 16


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_q8g32_asym_{rev}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


def _packB_bytes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack uint8 codes [N, K] into `bits`-bit stream bytes [N, K*bits/8] (8 codes per `bits` bytes)."""
    n, k = codes.shape
    c = codes.view(n, k // 8, 8).to(torch.int64)
    acc = torch.zeros_like(c[..., 0])
    for i in range(8):
        acc = acc | (c[..., i] << (bits * i))
    b = acc.view(torch.uint8).view(n, k // 8, 8)
    return b[..., :bits].reshape(n, k * bits // 8).contiguous()


def _pack7_bytes(codes: torch.Tensor) -> torch.Tensor:
    """Bit-pack uint8 codes (<=127) [N, K] into 7-bit stream bytes [N, K*7/8] (8 codes per 7 bytes)."""
    return _packB_bytes(codes, 7)


# Range shrink factors searched per group for 4-bit: each end of the group range is pulled toward its midpoint.
_SHRINK4 = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
_CHUNK_ELEMS4 = 1 << 20  # ~4 MiB fp32 per work tensor: stays cache-resident (sweep: 721 ms vs 990 ms at 1<<22)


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


def _search4_chunk(wf: torch.Tensor, search: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group 4-bit fit for wf [R,G,32] fp32. Returns (codes fp32 [R,G,32], scale [R,G,1], min [R,G,1])."""
    mn = wf.amin(-1, keepdim=True)
    mx = wf.amax(-1, keepdim=True)
    if not search:
        s, z = _sz4_from_range(mn, mx)
        q, _ = _codes4(wf, s, z)
        return q, s, z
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


def _iter4(weight: torch.Tensor, search: bool):
    """Yield (r0, r1, codes uint8 [r1-r0, K], sz half [r1-r0, K/32, 2]) over row chunks of a BF16 [N, K] weight."""
    n, k = weight.shape
    g = k // GROUP
    rows = max(1, _CHUNK_ELEMS4 // k)
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        wf = weight[r0:r1].float().view(r1 - r0, g, GROUP)
        q, s, z = _search4_chunk(wf, search)
        codes = q.to(torch.uint8).reshape(r1 - r0, k).contiguous()
        sz = torch.cat([s, z], dim=-1).half().contiguous()
        yield r0, r1, codes, sz


def quant4(weight: torch.Tensor, search: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """4-bit asymmetric group-32 codes [N, K] (0..15) and half2 (scale, min) [N, K/32, 2].
    search=False is plain per-group min/max; search=True picks the best shrink grid plus one LS refit by squared error."""
    n, k = weight.shape
    codes = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
    sz = torch.empty((n, k // GROUP, 2), dtype=torch.float16, device=weight.device)
    for r0, r1, c, s in _iter4(weight, search):
        codes[r0:r1] = c
        sz[r0:r1] = s
    return codes, sz


def pack4(weight: torch.Tensor, search: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed-4 bytes [N, K/2] (bit-packed by _packB_bytes) and half2 (scale, min) [N, K/32, 2]."""
    n, k = weight.shape
    p4 = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
    sz = torch.empty((n, k // GROUP, 2), dtype=torch.float16, device=weight.device)
    for r0, r1, c, s in _iter4(weight, search):
        p4[r0:r1] = _packB_bytes(c, 4)
        sz[r0:r1] = s
    return p4, sz


@dataclass
class Q8G32Asym:
    q: torch.Tensor               # uint8 [N_main, K]
    sz: torch.Tensor              # float16 [N_main, K // 32, 2]
    w_tail: torch.Tensor | None   # bfloat16 [N_tail, K] or None
    in_features: int
    p7: torch.Tensor | None = None    # packed-7 bytes [N_main, K*7/8] (Trial 206, env-gated)
    sz7: torch.Tensor | None = None   # float16 [N_main, K // 32, 2] for p7 codes
    p6: torch.Tensor | None = None    # packed-6 bytes [N_main, K*6/8] (Trial 209, env-gated, takes precedence over p7)
    sz6: torch.Tensor | None = None
    mp6: torch.Tensor | None = None   # Trial 236 mixed: packed-6 bytes for the top-60% sensitivity rows
    msz6: torch.Tensor | None = None
    mp5: torch.Tensor | None = None   # Trial 236 mixed: packed-5 bytes for the bottom-40% rows
    msz5: torch.Tensor | None = None
    perm: torch.Tensor | None = None  # Trial 236 mixed: computed-row -> original row index map
    p6g64: torch.Tensor | None = None  # Trial 243: packed-6 bytes with group-64 scales
    sz6g64: torch.Tensor | None = None
    p4: torch.Tensor | None = None    # packed-4 bytes [N_main, K/2], searched range (HIBANA_NEMOCHONK_4BIT families)
    sz4: torch.Tensor | None = None   # float16 [N_main, K // 32, 2] for p4 codes
    p5: torch.Tensor | None = None    # packed-5 bytes [N_main, K*5/8] (GPTQ 5-bit GDP)
    sz5: torch.Tensor | None = None   # float16 [N_main, K // 32, 2] for p5 codes
    w_tail_p4: torch.Tensor | None = None  # Hadamard-rotated BF16 tail for M<=8 p4 path (leaves w_tail intact for M>8)
    had_b: int = 0                    # Block-Hadamard size (0 = disabled)

    @property
    def out_features(self) -> int:
        return self.q.shape[0] + (self.w_tail.shape[0] if self.w_tail is not None else 0)

    @property
    def bytes(self) -> int:
        b = self.q.numel() + self.sz.numel() * 2 + (self.w_tail.numel() * 2 if self.w_tail is not None else 0)
        if self.p7 is not None:
            b += self.p7.numel() + self.sz7.numel() * 2
        if self.p6 is not None:
            b += self.p6.numel() + self.sz6.numel() * 2
        if self.mp6 is not None:
            b += self.mp6.numel() + self.msz6.numel() * 2 + self.mp5.numel() + self.msz5.numel() * 2
        if self.p6g64 is not None:
            b += self.p6g64.numel() + self.sz6g64.numel() * 2
        if self.p4 is not None:
            b += self.p4.numel() + self.sz4.numel() * 2
        if self.p5 is not None:
            b += self.p5.numel() + self.sz5.numel() * 2
        if self.w_tail_p4 is not None:
            b += self.w_tail_p4.numel() * 2
        return b


_HAD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _hadamard_matrix(b: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    key = (b, str(device), dtype)
    h = _HAD_CACHE.get(key)
    if h is None:
        import math
        m = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        while m.shape[0] < b:
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        h = (m / math.sqrt(b)).to(dtype).contiguous()
        _HAD_CACHE[key] = h
    return h


def pack(weight: torch.Tensor, tail_rows: int = 0, bits4: bool = False, had_block: int = 0) -> Q8G32Asym:
    n, k = weight.shape
    if not weight.is_cuda or weight.dtype != torch.bfloat16 or k % GROUP != 0:
        raise ValueError("Q8G32Asym requires CUDA BF16 [N, K] with K % 32 == 0")
    if tail_rows > 0:
        w_main = weight[:n - tail_rows].contiguous()
        w_tail = weight[n - tail_rows:].contiguous()
    else:
        w_main = weight.contiguous()
        w_tail = None
    q, sz = module().pack_q8g32_asym(w_main)
    obj = Q8G32Asym(q, sz, w_tail, k)
    if bits4:
        # 4-bit layers keep the 8-bit copy for M>8 but skip the 6-bit copy to save memory.
        if had_block > 0 and k % had_block == 0:
            hf = _hadamard_matrix(had_block, weight.device, torch.float32)
            w_rot = (w_main.float().view(w_main.shape[0], k // had_block, had_block) @ hf).to(torch.bfloat16).reshape_as(w_main).contiguous()
            obj.p4, obj.sz4 = pack4(w_rot)
            if w_tail is not None:
                obj.w_tail_p4 = (w_tail.float().view(w_tail.shape[0], k // had_block, had_block) @ hf).to(torch.bfloat16).reshape_as(w_tail).contiguous()
            obj.had_b = had_block
            del w_rot
        else:
            obj.p4, obj.sz4 = pack4(w_main)
    elif (os.environ.get("HIBANA_NEMOCHONK_Q8_6BIT", "0") == "1"
          and n >= int(os.environ.get("HIBANA_NEMOCHONK_Q8_6BIT_MIN_ROWS", "8192") or 0)):
        codes6, sz6 = module().pack_q8g32_asym6(w_main)
        obj.p6 = _packB_bytes(codes6, 6)
        obj.sz6 = sz6
    elif os.environ.get("HIBANA_NEMOCHONK_Q8_7BIT", "0") == "1":
        codes7, sz7 = module().pack_q8g32_asym7(w_main)
        obj.p7 = _pack7_bytes(codes7)
        obj.sz7 = sz7
    return obj


def gemv4(x: torch.Tensor, p4: torch.Tensor, sz4: torch.Tensor) -> torch.Tensor:
    """Packed-4 GEMV for 1..8 rows, no tail (used by MxFp8Linear 4-bit copies)."""
    return module().q8g32_packed4_gemv(x.contiguous(), p4, sz4)


def gemv4_relu2(x: torch.Tensor, p4: torch.Tensor, sz4: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Packed-4 GEMV with clamped relu2 on the output, for 1..8 rows, no tail."""
    return module().q8g32_packed4_gemv_relu2(x.contiguous(), p4, sz4, float(clamp_scale))


def gemv(x: torch.Tensor, q8: Q8G32Asym) -> torch.Tensor:
    xc = x.contiguous()
    if q8.p4 is not None and 1 <= xc.shape[0] <= 8:
        if q8.had_b > 0:
            b = q8.had_b
            hb = _hadamard_matrix(b, xc.device, xc.dtype)
            xc_in = (xc.view(xc.shape[0], xc.shape[1] // b, b) @ hb).reshape_as(xc).contiguous()
            wt = q8.w_tail_p4 if q8.w_tail_p4 is not None else q8.w_tail
        else:
            xc_in = xc
            wt = q8.w_tail
        if wt is not None:
            return module().q8g32_packed4_gemv_with_bf16_tail(xc_in, q8.p4, q8.sz4, wt)
        return module().q8g32_packed4_gemv(xc_in, q8.p4, q8.sz4)
    if q8.p5 is not None and 1 <= xc.shape[0] <= 8:
        if q8.w_tail is not None:
            return module().q8g32_packed5_gemv_with_bf16_tail(xc, q8.p5, q8.sz5, q8.w_tail)
        return module().q8g32_packed5_gemv(xc, q8.p5, q8.sz5)
    if q8.p6g64 is not None and 1 <= xc.shape[0] <= 8:
        # Trial 243 group-64 packed-6: scales stored once per 64 weights; tail via F.linear.
        main = module().q8g32_packed6_g64_gemv(xc, q8.p6g64, q8.sz6g64)
        if q8.w_tail is not None:
            return torch.cat([main, torch.nn.functional.linear(xc, q8.w_tail)], dim=1)
        return main
    if q8.mp6 is not None and 1 <= xc.shape[0] <= 4:
        # Trial 237 mixed-level single launch: packed-6 rows + packed-5 rows in permuted order,
        # unpermuted here; tail via F.linear. (M=5..8 falls through to packed-6 full storage.)
        main = module().q8g32_mixed_gemv(xc, q8.mp6, q8.msz6, q8.mp5, q8.msz5, int(q8.mp6.shape[0]))
        out = torch.empty((xc.shape[0], main.shape[1]), dtype=xc.dtype, device=xc.device)
        out.index_copy_(1, q8.perm, main)
        if q8.w_tail is not None:
            return torch.cat([out, torch.nn.functional.linear(xc, q8.w_tail)], dim=1)
        return out
    if q8.p6 is not None and 1 <= xc.shape[0] <= 8:
        if q8.w_tail is not None:
            return module().q8g32_packed6_gemv_with_bf16_tail(xc, q8.p6, q8.sz6, q8.w_tail)
        return module().q8g32_packed6_gemv(xc, q8.p6, q8.sz6)
    if q8.p7 is not None and 1 <= xc.shape[0] <= 4:
        if q8.w_tail is not None:
            return module().q8g32_packed7_gemv_with_bf16_tail(xc, q8.p7, q8.sz7, q8.w_tail)
        return module().q8g32_packed7_gemv(xc, q8.p7, q8.sz7)
    if q8.w_tail is not None:
        return module().q8g32_asym_gemv_with_bf16_tail(xc, q8.q, q8.sz, q8.w_tail)
    return module().q8g32_asym_gemv(xc, q8.q, q8.sz)
