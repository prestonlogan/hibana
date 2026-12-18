"""Linear projections for NemoChonk-Nano: MXFP8 (native SM121 b12x) and BF16 (with optional lossless NF12 decode)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hibana.kernels import nf12 as nf12_mod
from hibana.weights.sharding import REPLICATED, Shard

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert FP32 power-of-two block scales to UE8M0 uint8 exponents."""
    if scale.dtype == torch.uint8:
        return scale.contiguous()
    bits = scale.to(torch.float32).view(torch.int32)
    return ((bits >> 23) & 0xFF).to(torch.uint8).contiguous()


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


_PLAN_CACHE: dict[tuple[int, int, str], object] = {}
_CAPACITY = 4096


def _get_mxfp8_plan(in_features: int, out_features: int, device: torch.device):
    key = (in_features, out_features, str(device))
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    query = blockscaled.BlockscaledQuery(
        recipe="mxfp8", num_tokens=_CAPACITY, in_features=in_features,
        padded_in_features=in_features, out_features=out_features, activation_mode="auto",
    )
    plan = blockscaled.plan_regimes(query, exact_m=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64))
    require_prepared(plan, "gemm.blockscaled_precision", device)
    _PLAN_CACHE[key] = plan
    return plan


class MxFp8Linear:
    """Checkpoint BF16 + FP32 qscale_weight served via native SM121 b12x MXFP8 blockscaled GEMM."""

    def __init__(self, qweight: torch.Tensor, e8m0_scale: torch.Tensor, shard: Shard = REPLICATED):
        from b12x.gemm.mxfp8_linear import pack_weight
        self.qweight = qweight.contiguous()
        self.scale = e8m0_scale.contiguous()
        self.packed = pack_weight(self.qweight, self.scale, recipe="mxfp8")
        self.plan = _get_mxfp8_plan(self.qweight.shape[1], self.qweight.shape[0], self.qweight.device)
        self.shard = shard
        self.w3 = None

    @classmethod
    def load(cls, w, prefixes: list[str], device: torch.device, shard: Shard = REPLICATED) -> "MxFp8Linear":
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
        return cls(shard(qw), shard(e8), shard=shard)

    @property
    def out_features(self) -> int:
        return self.qweight.shape[0]

    @property
    def in_features(self) -> int:
        return self.qweight.shape[1]

    @property
    def bytes(self) -> int:
        return self.qweight.numel() + self.scale.numel()

    def dequantize(self) -> torch.Tensor:
        s = (self.scale.to(torch.int32) << 23).view(torch.float32)
        return (self.qweight.float().view(self.out_features, self.scale.shape[1], -1) * s.unsqueeze(-1)).reshape(self.out_features, self.in_features)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import blockscaled
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        m = flat.shape[0]
        if m == 0:
            return torch.empty((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device)
        if m <= _CAPACITY:
            out = blockscaled.mm(flat, self.packed, plan=self.plan)
        else:
            out = torch.cat([blockscaled.mm(flat[i:i + _CAPACITY], self.packed, plan=self.plan)
                             for i in range(0, m, _CAPACITY)], dim=0)
        return out.reshape(*x.shape[:-1], self.out_features)


class Bf16Linear:
    """BF16 matrix with optional bit-exact lossless NF12 decode copy (`hibana.kernels.nf12`)."""

    def __init__(self, weight: torch.Tensor, *, parts: tuple[int, ...] | None = None, use_nf12: bool = False,
                 shard: Shard = REPLICATED):
        self.weight = weight.contiguous()
        self.scale = None
        self.shard = shard
        self.w3 = None
        self.nf12 = nf12_mod.copy(self.weight, parts=parts) if (use_nf12 and self.weight.shape[1] % nf12_mod.CHUNK == 0) else None

    @classmethod
    def load(cls, w, names: list[str], device: torch.device, *, use_nf12: bool = False,
             shard: Shard = REPLICATED) -> "Bf16Linear":
        tensors = [w.get(n).to(device) for n in names]
        parts = tuple(t.shape[0] for t in tensors) if len(tensors) > 1 and len(tensors) <= 3 else None
        weight = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
        return cls(shard(weight), parts=parts, use_nf12=use_nf12, shard=shard)

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def bytes(self) -> int:
        return self.weight.numel() * 2 + (self.nf12.bytes if self.nf12 is not None else 0)

    def dequantize(self) -> torch.Tensor:
        return self.weight.float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        if self.nf12 is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and flat.is_contiguous() and flat.data_ptr() % 16 == 0:
            from hibana.kernels import inkling
            if 0 < rows <= inkling.GEMV_ROWS:
                return inkling.gemv(flat, self.nf12).reshape(*x.shape[:-1], self.out_features)
            if inkling.GEMV_ROWS < rows <= inkling.QKV_ROWS:
                splits = inkling.qkv_splits(self.out_features, self.in_features, flat.device) if len(self.nf12.parts) == 1 else 1
                return inkling.qkv(flat, self.nf12, splits=splits).reshape(*x.shape[:-1], self.out_features)
        return F.linear(flat, self.weight).reshape(*x.shape[:-1], self.out_features)
