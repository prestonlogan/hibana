"""Linear projections for NemoChonk-Nano: MXFP8 (native SM121 b12x) and BF16 (with optional lossless NF12 decode)."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from hibana.engine.config import current
from hibana.kernels import nf12 as nf12_mod
from hibana.weights.sharding import REPLICATED, Shard

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def fourbit_enabled(prefix: str, family: str) -> bool:
    """Opt-in 4-bit weights: HIBANA_NEMOCHONK_4BIT is a comma list of gdp, latup, shared, ffn, mtp (default off).
    MTP layers (prefix mtp_layers.*) belong only to `mtp`, never to the other families."""
    fams = {f.strip() for f in os.environ.get("HIBANA_NEMOCHONK_4BIT", "").split(",") if f.strip()}
    if prefix.startswith("mtp"):
        return "mtp" in fams
    return family in fams


_REQUANTIZED: dict[str, object] = {}


def requantized(kind: str, name: str, device: torch.device) -> dict[str, torch.Tensor] | None:
    """Error-minimizing (GPTQ) low-bit copies of one matrix, made ahead of time from the published weights.

    HIBANA_NEMOCHONK_REQUANT_DIR holds gdp5.safetensors ({layer}.p5, .sz5) and mxfp6.safetensors ({prefix}.p6, .p6_exp).
    Unset, or a matrix that is not in the file: None, and the caller rounds the published weights itself."""
    root = os.environ.get("HIBANA_NEMOCHONK_REQUANT_DIR", "")
    if not root:
        return None
    path = os.path.join(root, f"{kind}.safetensors")
    if path not in _REQUANTIZED:
        from safetensors import safe_open
        f = safe_open(path, framework="pt", device="cpu")
        _REQUANTIZED[path] = (f, frozenset(f.keys()))
    f, keys = _REQUANTIZED[path]
    fields = ("p5", "sz5") if kind == "gdp5" else ("p6", "p6_exp")
    if f"{name}.{fields[0]}" not in keys:
        return None
    return {k: f.get_tensor(f"{name}.{k}").to(device).contiguous() for k in fields}


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert FP32 power-of-two block scales to UE8M0 uint8 exponents."""
    if scale.dtype == torch.uint8:
        return scale.contiguous()
    bits = scale.to(torch.float32).view(torch.int32)
    return ((bits >> 23) & 0xFF).to(torch.uint8).contiguous()


def _sim6_codes(qw: torch.Tensor, e8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP6 E2M3 codes for MXFP8 (qw, e8): per-32 pow2 scale from block amax (max E2M3 7.5),
    nearest E2M3 value. Returns (codes uint8 [N,K] = sign<<5|exp<<3|mant, ps_exp_biased uint8 [N,K/32])."""
    n, k = qw.shape
    g = k // 32
    scale_f32 = (e8.to(torch.int32) << 23).view(torch.float32)
    v = qw.float().view(n, g, 32) * scale_f32[:, :, None]
    amax = v.abs().amax(-1).clamp(min=1e-12)
    ps_exp = torch.ceil(torch.log2(amax / 7.5))
    ps = torch.exp2(ps_exp)
    scaled = v / ps[:, :, None]
    mags = torch.cat([
        torch.arange(16, device=qw.device, dtype=torch.float32) / 8.0,
        (1.0 + torch.arange(8, device=qw.device, dtype=torch.float32) / 8.0) * 2.0,
        (1.0 + torch.arange(8, device=qw.device, dtype=torch.float32) / 8.0) * 4.0,
    ])
    a = scaled.abs()
    idx = torch.searchsorted(mags, a.reshape(-1)).clamp(1, mags.numel() - 1).view_as(a)
    lo = mags[idx - 1]
    hi = mags[idx]
    grid_idx = torch.where(a - lo <= hi - a, idx - 1, idx)
    exp = (grid_idx // 8).clamp(max=3)
    mant = grid_idx - exp * 8
    sign = (scaled < 0).to(torch.uint8)
    codes = ((sign << 5) | (exp.to(torch.uint8) << 3) | mant.to(torch.uint8)).reshape(n, k).contiguous()
    ps_biased = (ps_exp + 127.0).to(torch.uint8).contiguous()
    return codes, ps_biased


def _pack6_dense_bytes(codes: torch.Tensor) -> torch.Tensor:
    """Pack [N,K] 6-bit codes into [N, K*3/4] bytes: 16 codes per 12-byte chunk, little-endian bitstream."""
    n, k = codes.shape
    c = codes.view(n, k // 16, 16).to(torch.int32)
    w0 = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18) | (c[..., 4] << 24) | ((c[..., 5] & 3) << 30)
    w1 = (c[..., 5] >> 2) | (c[..., 6] << 4) | (c[..., 7] << 10) | (c[..., 8] << 16) | (c[..., 9] << 22) | ((c[..., 10] & 15) << 28)
    w2 = (c[..., 10] >> 4) | (c[..., 11] << 2) | (c[..., 12] << 8) | (c[..., 13] << 14) | (c[..., 14] << 20) | (c[..., 15] << 26)
    words = torch.stack([w0, w1, w2], dim=-1).to(torch.int32)
    return words.view(torch.uint8).reshape(n, (k // 16) * 12).contiguous()


def _pack6_sparse_bytes(codes: torch.Tensor) -> torch.Tensor:
    """Pack [N,K] codes into [K/32, N/4, 128] sparse-col blocks: per (k-group, col-quad), 32 k x 4 cols,
    one aligned uint32 per k (4 codes at shifts 0/6/12/18, top byte zero)."""
    n, k = codes.shape
    g = k // 32
    c = codes.view(n, g, 32).permute(1, 2, 0).contiguous().view(g, 32, n // 4, 4).to(torch.int32)
    w24 = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    by = w24.view(torch.uint8).view(g, 32, n // 4, 4)   # [G, 32k, N/4, 4B]
    by = by.permute(0, 2, 1, 3).contiguous()            # [G, N/4, 32k, 4B]
    return by.view(g, n // 4, 128).contiguous()


def quantize_weight_to_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 [N, K] weight with its [N, K//32] FP32 or UE8M0 block scale into (E4M3, UE8M0)."""
    m, n = scale.shape
    if weight.shape[0] % m or weight.shape[1] % n:
        raise ValueError(f"weight {tuple(weight.shape)} not divisible by scale {tuple(scale.shape)}")
    if scale.dtype == torch.uint8:
        e8m0 = scale.contiguous()
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale.to(torch.float32)
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.float().view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    qweight = scaled.clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).contiguous()
    return qweight, e8m0


_PLAN_CACHE: dict[tuple[int, int, str], tuple[object, dict[int, object]]] = {}
_CAPACITY = 4096

# Measured GB10 SM121 b12x MXFP8 tile winners (cold L2 sweep): (N, K) -> (mode, tile_n, tile_k, split_k)
_TUNED_MXFP8: dict[tuple[int, int], tuple[str, int, int, int]] = {
    (4096, 3072): ("a16", 64, 64, 8),     # shared_w1
    (3072, 4096): ("a16", 64, 128, 1),    # shared_w2 & dsa_o
    (12288, 3072): ("a16", 64, 128, 8),   # dense_w1
    (3072, 12288): ("a16", 64, 128, 8),   # dense_w2
    (4608, 3072): ("a16", 64, 128, 8),    # dsa_qkv
    (3072, 6144): ("a16", 64, 128, 1),    # mtp_linear
    (19968, 3072): ("a16", 64, 128, 1),   # gdp_wqkv_gate (222 GB/s)
    (3072, 1536): ("a16", 64, 128, 1),    # gdp_wo
    (262144, 3072): ("a16", 128, 128, 1), # lm_head (227 GB/s at M=4)
}


def _get_mxfp8_plan(in_features: int, out_features: int, device: torch.device):
    key = (in_features, out_features, str(device))
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    import logging
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    log = logging.getLogger("b12x.preparation")
    prev = log.level
    log.setLevel(logging.ERROR)
    try:
        query = blockscaled.BlockscaledQuery(
            recipe="mxfp8", num_tokens=_CAPACITY, in_features=in_features,
            padded_in_features=in_features, out_features=out_features, activation_mode="auto",
        )
        query_out = blockscaled.BlockscaledQuery(
            recipe="mxfp8", num_tokens=_CAPACITY, in_features=in_features,
            padded_in_features=in_features, out_features=out_features, activation_mode="auto",
            output_mode="provided",
        )
        tuned: dict[int, object] = {}
        cfg_t = _TUNED_MXFP8.get((out_features, in_features))
        if cfg_t is not None:
            mode, tn, tk, sk = cfg_t
            bcfg = blockscaled.BlockscaledConfig(mode=mode, tile_m=None, tile_n=tn, tile_k=tk, split_k=sk)
            for m in (1, 2, 3, 4, 5, 6, 8, 12, 16):
                q_m = blockscaled.BlockscaledQuery(
                    recipe="mxfp8", num_tokens=m, expected_m=m, in_features=in_features,
                    padded_in_features=in_features, out_features=out_features, activation_mode=mode,
                )
                pm = blockscaled.plan(q_m, override=bcfg)
                require_prepared(pm, "gemm.blockscaled_precision", device)
                tuned[m] = pm
        exact = tuple(m for m in (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64) if m not in tuned)
        plan = blockscaled.plan_regimes(query, exact_m=exact)
        require_prepared(plan, "gemm.blockscaled_precision", device)
        out_plan = blockscaled.plan(query_out)
        require_prepared(out_plan, "gemm.blockscaled_precision", device)
        query8192 = blockscaled.BlockscaledQuery(  # Trial 290: single-call auto plan for 4096 < m <= 8192
            recipe="mxfp8", num_tokens=8192, in_features=in_features,
            padded_in_features=in_features, out_features=out_features, activation_mode="auto",
        )
        out_plan8192 = blockscaled.plan(query8192)
        require_prepared(out_plan8192, "gemm.blockscaled_precision", device)
    finally:
        log.setLevel(prev)
    _PLAN_CACHE[key] = (plan, tuned, out_plan, out_plan8192)
    return plan, tuned, out_plan, out_plan8192


class MxFp8Linear:
    """Checkpoint BF16 + FP32 qscale_weight served via native SM121 b12x MXFP8 blockscaled GEMM."""

    def __init__(self, qweight: torch.Tensor, e8m0_scale: torch.Tensor, shard: Shard = REPLICATED):
        from b12x.gemm.mxfp8_linear import pack_weight
        self.qweight = qweight.contiguous()
        self.scale = e8m0_scale.contiguous()
        self.packed = pack_weight(self.qweight, self.scale, recipe="mxfp8")
        self.plan, self.tuned, self.out_plan, self.out_plan8192 = _get_mxfp8_plan(self.qweight.shape[1], self.qweight.shape[0], self.qweight.device)
        self.shard = shard
        self.w3 = None
        self.w_col: torch.Tensor | None = None
        self.s_col: torch.Tensor | None = None
        self.p6: torch.Tensor | None = None          # packed-6 decode copy (Trial 189, env-gated)
        self.p6_exp: torch.Tensor | None = None
        self.p6s: torch.Tensor | None = None         # packed-6 sparse-col copy
        self.p6s_exp: torch.Tensor | None = None
        self.p4: torch.Tensor | None = None          # packed-4 decode copy (HIBANA_NEMOCHONK_4BIT, built from dequantized weights)
        self.sz4: torch.Tensor | None = None
        self._p6_family = ""
        self._dense6_multi = current().nemochonk_mxfp6_multi
        self._out_features = qweight.shape[0]
        self._in_features = qweight.shape[1]

    @classmethod
    def from_bf16(cls, w_bf: torch.Tensor, shard: Shard = REPLICATED) -> "MxFp8Linear":
        """Quantize a BF16 weight matrix [N, K] into exact OCP MXFP8 (E4M3 + per-32 UE8M0) on GPU."""
        n, k = w_bf.shape
        w_blk = w_bf.float().view(n, k // 32, 32)
        amax = w_blk.abs().amax(dim=-1).clamp(min=1e-12)
        scale = amax / 448.0
        s_bits = (scale.view(torch.int32) + 0x7FFFFF) & 0x7F800000
        s_f32 = s_bits.view(torch.float32)
        e8m0 = ((s_bits >> 23) & 0xFF).to(torch.uint8).contiguous()
        qw = (w_blk / s_f32.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k).contiguous()
        return cls(qw, e8m0, shard=shard)

    @classmethod
    def load(cls, w, prefixes: list[str], device: torch.device, shard: Shard = REPLICATED,
             fourbit: bool = False) -> "MxFp8Linear":
        qweights, scales = [], []
        for p in prefixes:
            wt = w.get(f"{p}.weight").to(device)
            sc = w.get(f"{p}.qscale_weight").to(device)
            qw, e8 = quantize_weight_to_mxfp8(wt, sc)
            qweights.append(qw)
            scales.append(e8)
            del wt, sc
        qw = qweights[0] if len(qweights) == 1 else torch.cat(qweights, dim=0)
        e8 = scales[0] if len(scales) == 1 else torch.cat(scales, dim=0)
        obj = cls(shard(qw), shard(e8), shard=shard)
        if fourbit:
            # Built from the dequantized MXFP8 values (exact in BF16) before any later enable_sparse_col drops qweight.
            from hibana.kernels import q8g32_asym as q8asym_mod
            obj.p4, obj.sz4 = q8asym_mod.pack4(obj.dequantize().to(torch.bfloat16))
        _p6_fams = [s for s in os.environ.get("HIBANA_NEMOCHONK_MXFP6_FAMILIES", "").split(",") if s]
        if _p6_fams and not fourbit:  # a 4-bit layer gets no 6-bit copy
            _p0 = prefixes[0]
            _fam = ("mtp" if _p0.startswith("mtp") else
                    "shared" if ".shared_experts." in _p0 else
                    "ffn" if ".ffn.ffn." in _p0 else
                    "attn" if (".attention." in _p0 or ".indexer." in _p0) else "")
            if _fam in _p6_fams:
                packed6 = requantized("mxfp6", _p0, device)
                if packed6 is not None:
                    obj.p6, obj.p6_exp = packed6["p6"], packed6["p6_exp"]
                else:
                    _codes, obj.p6_exp = _sim6_codes(obj.qweight, obj.scale)
                    obj.p6 = _pack6_dense_bytes(_codes)
                obj._p6_family = _fam
        return obj

    @property
    def out_features(self) -> int:
        return self._out_features

    @property
    def in_features(self) -> int:
        return self._in_features

    @property
    def bytes(self) -> int:
        if self.w_col is not None:
            b = self.w_col.numel() + self.s_col.numel()
        elif self.qweight is not None:
            b = self.qweight.numel() + self.scale.numel()
        else:
            b = 0
        if self.p6 is not None:
            b += self.p6.numel() + self.p6_exp.numel()
        if self.p6s is not None:
            b += self.p6s.numel() + self.p6s_exp.numel()
        if self.p4 is not None:
            b += self.p4.numel() + self.sz4.numel() * 2
        return b

    def enable_sparse_col(self) -> None:
        """Convert decode weights in-place to column-major [K, N] for inline-ballot zero-skipping (0 extra RAM!)."""
        if self.w_col is not None or self.qweight is None:
            return
        # NOTE (Trial 189): packed-6 sparse-col storage is intentionally not built here.
        # At ~87% activation sparsity the MXFP8 sparse-col kernel touches ~4 cache lines
        # per (group, chunk); any per-quad packed layout touches 32. Shared w2 keeps MXFP8 sparse.
        self.w_col = self.qweight.view(torch.uint8).t().contiguous()
        self.s_col = self.scale.t().contiguous()
        self.qweight = None
        self.scale = None

    def dequantize_rows(self, r0: int, r1: int) -> torch.Tensor:
        s = (self.scale[r0:r1].to(torch.int32) << 23).view(torch.float32)
        return (self.qweight[r0:r1].float().view(r1 - r0, self.scale.shape[1], -1) * s.unsqueeze(-1)).reshape(r1 - r0, self.in_features)

    def gather_fp32_rows(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1)
        s = (self.scale.index_select(0, flat).to(torch.int32) << 23).view(torch.float32)
        qw = self.qweight.index_select(0, flat).float().view(flat.numel(), self.scale.shape[1], -1)
        return (qw * s.unsqueeze(-1)).reshape(*indices.shape, self.in_features)

    def dequantize(self) -> torch.Tensor:
        s = (self.scale.to(torch.int32) << 23).view(torch.float32)
        return (self.qweight.float().view(self.out_features, self.scale.shape[1], -1) * s.unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def _use_dense6_multi(self, rows: int) -> bool:
        return (
            9 <= rows <= 12 and self._dense6_multi
            and self.p6 is not None and self.p4 is None and self.w_col is None and self.p6s is None
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import blockscaled
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        m = flat.shape[0]
        if m == 0:
            return torch.empty((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device)
        if ((m <= 8 or self._use_dense6_multi(m)) and flat.is_cuda and flat.dtype == torch.bfloat16 and (self.in_features % 32 == 0)
                and os.environ.get("HIBANA_NEMOCHONK_CUDA_MXFP8", "1") == "1"):
            from hibana.kernels import mxfp8_gemv
            if self.p4 is not None:
                from hibana.kernels import q8g32_asym as q8asym_mod
                out = q8asym_mod.gemv4(flat, self.p4, self.sz4)
            elif self.p6s is not None:
                out = mxfp8_gemv.sparse_col6(flat, self.p6s, self.p6s_exp)
            elif self.w_col is not None:
                out = mxfp8_gemv.sparse_col(flat, self.w_col, self.s_col)
            elif self.p6 is not None:
                out = mxfp8_gemv.gemv6(flat, self.p6, self.p6_exp)
            else:
                out = mxfp8_gemv.gemv(flat, self.qweight, self.scale)
            return out.reshape(*x.shape[:-1], self.out_features)
        if m <= _CAPACITY:
            out = blockscaled.mm(flat, self.packed, plan=self.tuned.get(m, self.plan))
        elif m <= 8192:  # Trial 290: single 8192-capacity call (bitwise vs the 2x4096 chunk loop)
            out = blockscaled.mm(flat, self.packed, plan=self.out_plan8192)
        else:
            out = torch.empty((m, self.out_features), dtype=x.dtype, device=x.device)
            for i in range(0, m, _CAPACITY):
                blockscaled.mm(flat[i:i + _CAPACITY], self.packed, out=out[i:i + _CAPACITY], plan=self.out_plan)
        return out.reshape(*x.shape[:-1], self.out_features)

    def forward_relu2(self, x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        m = flat.shape[0]
        if (((0 < m <= 8 and self.qweight is not None) or self._use_dense6_multi(m))
                and flat.is_cuda and flat.dtype == torch.bfloat16 and (self.in_features % 32 == 0)
                and os.environ.get("HIBANA_NEMOCHONK_CUDA_MXFP8", "1") == "1"):
            from hibana.kernels import mxfp8_gemv
            if self.p4 is not None:
                from hibana.kernels import q8g32_asym as q8asym_mod
                return q8asym_mod.gemv4_relu2(flat, self.p4, self.sz4, clamp_scale).reshape(*x.shape[:-1], self.out_features)
            if self.p6 is not None:
                return mxfp8_gemv.gemv6_relu2(flat, self.p6, self.p6_exp, clamp_scale).reshape(*x.shape[:-1], self.out_features)
            return mxfp8_gemv.gemv_relu2(flat, self.qweight, self.scale, clamp_scale).reshape(*x.shape[:-1], self.out_features)
        from hibana.model.nemochonk.moe import clamped_relu2
        return clamped_relu2(self(x), clamp_scale)


class Bf16Linear:
    """BF16 matrix with optional bit-exact lossless NF12 decode copy (`hibana.kernels.nf12`)."""

    def __init__(self, weight: torch.Tensor, *, parts: tuple[int, ...] | None = None, use_nf12: bool = False,
                 use_q8asym: bool = False, q8asym_tail: int = 0, q8asym_bits: int = 0, q8asym_4bit: bool = False,
                 shard: Shard = REPLICATED):
        self.weight = weight.contiguous()
        self.scale = None
        self.shard = shard
        self.w3 = None
        self.q8asym = None
        self.mxfp8_twin = None  # Trial 192: optional prefill-only MXFP8 twin (GDP only, env-gated)
        self.head_stage1 = None  # Trial 226: optional partial-K NF11 pack for two-stage head scan (lm_head only)
        self.head_stage1_w2 = None  # Full-K 2-bit shortlist stage-1 (lm_head only)
        self.head_stage1_r = 512
        if use_q8asym and self.weight.is_cuda and self.weight.shape[1] % 32 == 0:
            from hibana.kernels import q8g32_asym as q8asym_mod
            if q8asym_bits == 7:  # Trial 258: per-linear packed-7 override (latent down asym-7bit)
                _n_main = self.weight.shape[0] - q8asym_tail
                _c7, _sz7 = q8asym_mod.module().pack_q8g32_asym7(self.weight[:_n_main].contiguous())
                _obj = q8asym_mod.Q8G32Asym(_c7, _sz7, self.weight[_n_main:].contiguous() if q8asym_tail else None, self.weight.shape[1])
                _obj.p7 = q8asym_mod._packB_bytes(_c7, 7)
                _obj.sz7 = _sz7
                self.q8asym = _obj
            else:
                self.q8asym = q8asym_mod.pack(self.weight, tail_rows=q8asym_tail, bits4=q8asym_4bit)
            self.nf11 = None
            self.nf12 = None
        else:
            use_nf11 = (os.environ.get("HIBANA_NEMOCHONK_NF11", "0") == "1"
                        and use_nf12 and self.weight.is_cuda and self.weight.shape[1] % 1024 == 0)
            if use_nf11:
                from hibana.kernels import nf11 as nf11_mod
                self.nf11 = nf11_mod.pack(self.weight)
                self.nf12 = None
            else:
                self.nf11 = None
                self.nf12 = nf12_mod.copy(self.weight, parts=parts) if (use_nf12 and self.weight.shape[1] % nf12_mod.CHUNK == 0) else None

    @classmethod
    def load(cls, w, names: list[str], device: torch.device, *, use_nf12: bool = False,
             use_q8asym: bool = False, q8asym_tail: int = 0, q8asym_bits: int = 0, q8asym_4bit: bool = False,
             shard: Shard = REPLICATED) -> "Bf16Linear":
        tensors = [w.get(n).to(device) for n in names]
        parts = tuple(t.shape[0] for t in tensors) if len(tensors) > 1 and len(tensors) <= 3 else None
        weight = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
        return cls(shard(weight), parts=parts, use_nf12=use_nf12, use_q8asym=use_q8asym, q8asym_tail=q8asym_tail, q8asym_bits=q8asym_bits,
                   q8asym_4bit=q8asym_4bit, shard=shard)

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def bytes(self) -> int:
        return (self.weight.numel() * 2 + (self.q8asym.bytes if self.q8asym is not None else 0)
                + (self.nf11.bytes if self.nf11 is not None else 0) + (self.nf12.bytes if self.nf12 is not None else 0)
                + (self.head_stage1.bytes if self.head_stage1 is not None else 0) + (self.head_stage1_w2.bytes if self.head_stage1_w2 is not None else 0))

    def dequantize(self) -> torch.Tensor:
        return self.weight.float()

    def forward_compact(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The w2 shortlist's token ids and BF16 rescored logits for a small verify batch."""
        from hibana.kernels import w3, nemochonk_ops

        k = self.head_stage1_w2.in_features
        stage1 = w3.w3_linear(flat[:, :k].contiguous(), self.head_stage1_w2)
        cand = stage1.topk(self.head_stage1_r, dim=-1).indices
        exact = nemochonk_ops.bf16_gather_dot(flat, self.weight, cand).to(flat.dtype)
        return cand, exact

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        if self.q8asym is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and 0 < rows <= 16:
            from hibana.kernels import q8g32_asym as q8asym_mod
            multi = 5 <= rows <= 12 and current().nemochonk_q8_packed5_multi
            return q8asym_mod.gemv(flat, self.q8asym, multi=multi).reshape(*x.shape[:-1], self.out_features)
        if self.head_stage1_w2 is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and 0 < rows <= 16:
            cand, exact = self.forward_compact(flat)
            out = torch.full((rows, self.out_features), float("-inf"), dtype=x.dtype, device=x.device)
            out.scatter_(1, cand, exact)
            return out.reshape(*x.shape[:-1], self.out_features)
        if self.nf11 is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and 0 < rows <= 16:
            from hibana.kernels import nf11 as nf11_mod
            if self.head_stage1 is not None:
                d = self.head_stage1.in_features
                part = nf11_mod.gemv(flat[:, :d].contiguous(), self.head_stage1)
                cand = part.topk(1024, dim=-1).indices
                from hibana.kernels import nemochonk_ops
                exact = nemochonk_ops.bf16_gather_dot(flat, self.weight, cand)
                out = torch.full((rows, self.out_features), float("-inf"), dtype=x.dtype, device=x.device)
                out.scatter_(1, cand, exact.to(x.dtype))
                return out.reshape(*x.shape[:-1], self.out_features)
            return nf11_mod.gemv(flat, self.nf11).reshape(*x.shape[:-1], self.out_features)
        if self.nf12 is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and flat.is_contiguous() and flat.data_ptr() % 16 == 0:
            from hibana.kernels import inkling
            if 0 < rows <= inkling.GEMV_ROWS:
                return inkling.gemv(flat, self.nf12).reshape(*x.shape[:-1], self.out_features)
            if inkling.GEMV_ROWS < rows <= inkling.QKV_ROWS:
                splits = inkling.qkv_splits(self.out_features, self.in_features, flat.device) if len(self.nf12.parts) == 1 else 1
                return inkling.qkv(flat, self.nf12, splits=splits).reshape(*x.shape[:-1], self.out_features)
        if self.mxfp8_twin is not None and flat.is_cuda and flat.dtype == torch.bfloat16:
            return self.mxfp8_twin(flat).reshape(*x.shape[:-1], self.out_features)
        return F.linear(flat, self.weight).reshape(*x.shape[:-1], self.out_features)
