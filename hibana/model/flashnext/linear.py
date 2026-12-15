# SPDX-License-Identifier: Apache-2.0
"""Trunk projections. The checkpoint ships them in BF16; the engine keeps an FP8 copy with per-row
weight scales and quantizes activations per call (the draft's dynamic scheme), or the BF16
matrix itself for parity runs. A 3-bit decode copy can be attached later like the draft's.
FP8 matrices carry one scale per output row, with activations scaled per token.

HIBANA_TRUNK_KEEP_BF16=<regex> keeps the matching projections in BF16 (a diagnostic: which
module's quantization moves the logits, `profiling/flashnext_quant.py`)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import torch

from hibana.weights.sharding import REPLICATED, Shard
from hibana.kernels import hyper_prefill, prefill_gemm

FP8_MAX = 448.0
GEMV_MAX_ROWS = 4


@dataclass
class TrunkLinear:
    weight: torch.Tensor  # [N, K] bf16, float8_e4m3fn with `scale`, or uint8 packed NVFP4 with `nvfp4`
    scale: torch.Tensor | None = None  # [N, 1] fp32 weight scales, or [1, 1] for a legacy per-tensor matrix
    w3: object = None  # optional 3-bit decode copy (hibana.kernels.w3.W3Weight)
    nf12: object = None  # optional lossless 12-bit copy of a BF16 matrix, which Inkling's decode reads (hibana.kernels.nf12.Nf12)
    nvfp4: tuple[torch.Tensor, ...] | None = None  # optional NVFP4 (w_fp4, w_sf_swz, w_pack, sf_pack, inv_gs_w, n_out, k_in)
    shard: Shard = REPLICATED  # which part of the checkpoint's matrix this rank holds (its 3-bit copy loads the same)

    @classmethod
    def from_bf16(cls, weight: torch.Tensor, precision: str, shard: Shard = REPLICATED,
                  keep_fp8: bool = False) -> "TrunkLinear":
        """`weight` is the checkpoint's whole matrix; this rank keeps its `shard`, quantized with the whole matrix's
        scale, so every rank's part is exactly its rows or columns of the single-GPU copy."""
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError("trunk projections are BF16 matrices in the checkpoint")
        if precision == "bf16":
            return cls(shard(weight).contiguous(), shard=shard)
        if precision == "nvfp4":
            sharded = shard(weight).contiguous()
            n, k = sharded.shape
            if n >= 1024 and k >= 512 and n % 128 == 0 and k % 512 == 0 and sharded.is_cuda:
                from hibana.kernels.nvfp4_tc import pack_weight_mma
                w_amax = weight.float().abs().amax().clamp_min(1e-12)
                gs_w = (2688.0 / w_amax).reshape(1)
                w_fp4, w_sf_swz, w_pack, sf_pack = pack_weight_mma(sharded, gs_w)
                inv_gs_w = (1.0 / gs_w).reshape(1)
                if keep_fp8:
                    # lm_head only runs M <= 16 in decode/verify; keep FP8 for ShortlistHead and M > 16 fallback.
                    scale = (weight.float().abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
                    scale = shard.rows(scale).contiguous()
                    packed = (sharded.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                    nv = (None, None, w_pack, sf_pack, inv_gs_w, n, k)
                    return cls(packed.contiguous(), scale, nvfp4=nv, shard=shard)
                nv = (w_fp4, w_sf_swz, w_pack, sf_pack, inv_gs_w, n, k)
                return cls(w_fp4, None, nvfp4=nv, shard=shard)
            precision = "fp8"
        if precision != "fp8":
            raise ValueError(f"unknown trunk precision {precision!r}")
        scale = (weight.float().abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
        scale = shard.rows(scale).contiguous()
        packed = (shard(weight).float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        if os.environ.get("HIBANA_FP8_GEMV_FAST", "0") == "1":
            from hibana.kernels.fp8_gemv_cuda import prewarm_fast_gemv
            prewarm_fast_gemv(weight.device)
        return cls(packed.contiguous(), scale, shard=shard)

    @classmethod
    def load(cls, w, names: list[str], device, precision: str, shard: Shard = REPLICATED,
             keep_fp8: bool = False) -> "TrunkLinear":
        """One projection, or several fused along the output dimension; `shard` keeps this rank's part."""
        parts = [w.get(n).to(device) for n in names]
        weight = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        from hibana.engine.config import current
        keep = current().trunk_keep_bf16
        if keep and re.search(keep, names[0]):
            precision = "bf16"
        return cls.from_bf16(weight, precision, shard, keep_fp8=keep_fp8)

    @property
    def out_features(self) -> int:
        return self.nvfp4[5] if self.nvfp4 is not None else self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.nvfp4[6] if self.nvfp4 is not None else self.weight.shape[1]

    @property
    def bytes(self) -> int:
        copy = self.w3 if self.w3 is not None else self.nf12
        if copy is not None:
            return copy.bytes
        if self.nvfp4 is not None:
            return self.nvfp4[2].numel() + self.nvfp4[3].numel()
        scale_bytes = self.scale.numel() * self.scale.element_size() if self.scale is not None else 0
        return self.weight.numel() * self.weight.element_size() + scale_bytes

    def dequantize(self) -> torch.Tensor:
        return self.weight.float() * self.scale.float() if self.scale is not None else self.weight.float()

    def _uses_w3(self, rows: int) -> bool:
        if self.w3 is None:
            return False
        from hibana.kernels import w3
        return rows <= w3.NARROW_ROWS  # Flash-Next's trunk keeps the narrow kernel's 64 rows (the wide kernel is the 27B's)

    def split2(self, x: torch.Tensor, n1: int, n2: int) -> tuple[torch.Tensor, torch.Tensor]:
        """y1, y2 = (x @ W^T).split([n1, n2], dim=-1) without a post-GEMM contiguous copy when NVFP4 TC runs."""
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        if (self.nvfp4 is not None and not self._uses_w3(rows)
                and 1 <= rows <= 16 and flat.dtype == torch.bfloat16 and flat.is_cuda
                and n1 % 16 == 0 and n2 % 16 == 0):
            _, _, w_pack, sf_pack, inv_gs_w, _, _ = self.nvfp4
            from hibana.kernels.nvfp4_tc import nvfp4_w4a16_tc_split2
            o1, o2 = nvfp4_w4a16_tc_split2(flat.contiguous(), w_pack, sf_pack, inv_gs_w, n1, n2)
            return o1.reshape(*x.shape[:-1], n1), o2.reshape(*x.shape[:-1], n2)
        o1, o2 = self(x).split([n1, n2], dim=-1)
        return o1.contiguous(), o2.contiguous()

    def __call__(self, x: torch.Tensor, act: int = 0, amax_parts: torch.Tensor | None = None) -> torch.Tensor:
        """y = act(x) @ W^T. `act` (`flashnext_fused.ACT_*`) applies SiLU, or SiLU-mul to a [gate | up] input of
        twice the width, inside the FP8 quantization where it can (the BF16 activation is then never written);
        `amax_parts`: per-block maxima of |x| its producer computed (`grouped_gemma_rms(..., amax=True)`), which
        let the FP8 path quantize many rows in parallel. Either way the result is bitwise the unfused chain's."""
        from hibana.kernels import flashnext_fused as fk
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        k = self.in_features
        if self.nvfp4 is not None and not self._uses_w3(rows):
            w_fp4, w_sf_swz, w_pack, sf_pack, inv_gs_w, n_out, _ = self.nvfp4
            if rows <= 16 and flat.dtype == torch.bfloat16:
                if act == fk.ACT_SILU_MUL and k % 512 == 0 and n_out % 32 == 0:
                    from hibana.kernels.nvfp4_tc import nvfp4_w4a16_tc_silu_mul
                    out = nvfp4_w4a16_tc_silu_mul(flat.contiguous(), w_pack, sf_pack, inv_gs_w, n_out)
                    return out.reshape(*x.shape[:-1], n_out)
                if act == fk.ACT_SILU:
                    flat = torch.nn.functional.silu(flat)
                elif act == fk.ACT_SILU_MUL:
                    flat = fk.silu_mul(flat)
                from hibana.kernels.nvfp4_tc import nvfp4_w4a16_tc
                out = nvfp4_w4a16_tc(flat.contiguous(), w_pack, sf_pack, inv_gs_w, n_out)
                return out.reshape(*x.shape[:-1], n_out)
            if w_fp4 is not None:
                if act == fk.ACT_SILU:
                    flat = torch.nn.functional.silu(flat)
                elif act == fk.ACT_SILU_MUL:
                    flat = fk.silu_mul(flat)
                from flashinfer import mm_fp4
                from hibana.kernels.nvfp4_quant import nvfp4_dynamic_scale, nvfp4_quantize
                flat = flat.contiguous()
                gs_x, alpha = nvfp4_dynamic_scale(flat, inv_gs_w)
                x_fp4, x_sf = nvfp4_quantize(flat, gs_x)
                out = mm_fp4(x_fp4, w_fp4.T, x_sf, w_sf_swz.T, alpha, torch.bfloat16, backend="cutlass")
                return out.reshape(*x.shape[:-1], n_out)
        if self.scale is not None and act == fk.ACT_SILU_MUL and self._uses_w3(rows) and k % 32 == 0:
            # SiLU-mul straight into the 3-bit GEMM's grouped E4M3 input (one launch; the bits of silu_mul + quant_groups)
            from hibana.kernels import w3
            x_q, x_scale = fk.silu_mul_quant_groups(flat.contiguous())
            return w3.w3_linear(x_q, self.w3, x_scale).reshape(*x.shape[:-1], self.out_features)
        if self.scale is None or self._uses_w3(rows):
            if act == fk.ACT_SILU:
                flat = torch.nn.functional.silu(flat)
            elif act == fk.ACT_SILU_MUL:
                flat = fk.silu_mul(flat)
            if self._uses_w3(rows):
                from hibana.kernels import w3
                out = w3.w3_linear(flat.contiguous(), self.w3)
            else:
                out = flat @ self.weight.T
            return out.reshape(*x.shape[:-1], self.out_features)
        flat = flat.contiguous()
        rowwise = self.scale.ndim == 2 and self.scale.shape[0] > 1
        if (os.environ.get("HIBANA_TRUNK_INKLING_GEMV", "0") == "1" and 1 <= rows <= GEMV_MAX_ROWS
                and self.scale is not None and self.weight.dtype == torch.float8_e4m3fn and k % 256 == 0 and k <= 24576
                and self.out_features % 16 == 0 and flat.is_cuda and flat.dtype == torch.bfloat16):
            if act == fk.ACT_SILU:
                flat = torch.nn.functional.silu(flat)
            elif act == fk.ACT_SILU_MUL:
                flat = fk.silu_mul(flat)
            from hibana.kernels import inkling
            out = inkling.gemv(flat.contiguous(), self.weight, scales=self.scale.reshape(-1))
        elif rows <= GEMV_MAX_ROWS and k % 512 == 0 and k <= 8192:  # the CUDA GEMV kernel's shape rule
            # decode rows: the GEMV quantizes its input itself (one launch; the bits of quant_fp8_small + fp8_gemv_cuda)
            from hibana.kernels.fp8_gemv_cuda import fp8_gemv_quant_cuda, fp8_gemv_quant_rowwise_cuda
            if act == fk.ACT_SILU:
                flat = torch.nn.functional.silu(flat)
            elif act == fk.ACT_SILU_MUL:
                flat = fk.silu_mul(flat)
            if rowwise:
                if os.environ.get("HIBANA_FP8_GEMV_FAST", "0") == "1":
                    from hibana.kernels.fp8_gemv_cuda import fp8_gemv_quant_rowwise_fast_cuda
                    out = fp8_gemv_quant_rowwise_fast_cuda(flat, self.weight, self.scale)
                else:
                    out = fp8_gemv_quant_rowwise_cuda(flat, self.weight, self.scale)
            else:
                out = fp8_gemv_quant_cuda(flat, self.weight, self.scale)
        elif rows <= GEMV_MAX_ROWS and k % 16 == 0:  # other widths (mixers K=320/10240, shared down K=640)
            if act == fk.ACT_SILU:  # computed once here: per GEMV program, the precise SiLU costs more than a launch
                flat, act = torch.nn.functional.silu(flat), fk.ACT_NONE
            out = fk.fp8_gemv_quant_any(flat, self.weight, self.scale, act, amax_parts=amax_parts if act == fk.ACT_NONE else None)
        else:
            if act == fk.ACT_SILU:
                flat = torch.nn.functional.silu(flat)
            elif act == fk.ACT_SILU_MUL:
                flat = fk.silu_mul(flat)
            from hibana.engine.config import current
            tc_rows = current().trunk_tc_rows
            if (tc_rows >= rows > GEMV_MAX_ROWS and k % 256 == 0 and self.out_features % 16 == 0
                    and flat.dtype == torch.bfloat16):
                from hibana.kernels import inkling
                out = inkling.qkv(flat.contiguous(), self.weight, scales=self.scale.reshape(-1))
                return out.reshape(*x.shape[:-1], self.out_features)
            if rowwise:
                cache_key = "_hibana_fp8_rowwise"
                cacheable = act == fk.ACT_NONE and rows >= hyper_prefill.ROWS
                cached = getattr(x, cache_key, None) if cacheable else None
                if cached is not None and cached[0].shape == flat.shape:
                    x_q, x_scale = cached
                else:
                    x_q, x_scale = fk.quant_fp8_rowwise(flat)
                    if cacheable and x.shape == flat.shape:
                        try:
                            setattr(x, cache_key, (x_q, x_scale))
                        except AttributeError:
                            pass
                out = torch._scaled_mm(x_q, self.weight.T, scale_a=x_scale, scale_b=self.scale.T, out_dtype=torch.bfloat16)
                return out.reshape(*x.shape[:-1], self.out_features)
            pre = hyper_prefill.fp8_input(x) if act == fk.ACT_NONE else None
            if pre is not None:  # a hyper-connection's block input: its one shared FP8 copy
                x_q, x_scale = pre
            elif amax_parts is not None and act == fk.ACT_NONE:  # the producer's block maxima: a parallel quantization
                x_q, x_scale = fk.quant_fp8_parts(flat, amax_parts)
            elif flat.numel() <= 65536:  # decode rows: one-kernel quantization
                x_q, x_scale, _ = fk.quant_fp8_small(flat, self.scale)
            else:
                from hibana.kernels.draft_fp8 import quant_dynamic
                x_q, x_scale = quant_dynamic(flat)
            out = prefill_gemm.fp8_gemm(x_q, self.weight, x_scale, self.scale)  # a full 2K chunk's chosen algorithm, or None
            if out is None:
                out = torch._scaled_mm(x_q, self.weight.T, scale_a=x_scale, scale_b=self.scale, out_dtype=torch.bfloat16)
        return out.reshape(*x.shape[:-1], self.out_features)
