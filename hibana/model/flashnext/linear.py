# SPDX-License-Identifier: Apache-2.0
"""Trunk projections. The checkpoint ships them in BF16; the engine keeps an FP8 copy with one
weight scale and quantizes activations per call (the draft's dynamic scheme), or the BF16
matrix itself for parity runs, or an opt-in NVFP4 copy of its large matrices
(`HIBANA_FLASHNEXT_TRUNK=nvfp4`; BF16 activations up to `NVFP4_ROWS` rows). A 3-bit decode copy can be attached later like the draft's.
Flash-Next's trunk (`w8a16`) keeps the activations of calls up to `inkling.QKV_ROWS` rows in
BF16 instead (`small_rows`).

HIBANA_TRUNK_KEEP_BF16=<regex> keeps the matching projections in BF16 (a diagnostic: which
module's quantization moves the logits, `profiling/flashnext_quant.py`). Finer FP8 scales (per
row, per output channel) were measured and do not beat numerical noise."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from hibana.weights.sharding import REPLICATED, Shard
from hibana.kernels import hyper_prefill, prefill_gemm

FP8_MAX = 448.0
GEMV_MAX_ROWS = 4
NVFP4_ROWS = 16  # calls of up to this many rows read an NVFP4 matrix with BF16 activations (kernels/nvfp4_tc.py)


def small_rows(flat: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor | None = None, act: int = 0) -> torch.Tensor | None:
    """act(flat) @ weight.T for a few rows with BF16 activations and FP32 sums: `inkling.gemv` up to GEMV_ROWS rows,
    `inkling.qkv` (K a multiple of 256, split by `qkv_splits`, the activation of an E4M3 matrix's input inside) up to
    QKV_ROWS. `weight` E4M3 with its FP32 `scale`, or BF16 (up to GEMV_ROWS). None when neither takes the call."""
    from hibana.kernels import flashnext_fused as fk
    from hibana.kernels import inkling
    rows, k = flat.shape[0], weight.shape[1]
    # a BF16 matrix past GEMV_ROWS stays on cuBLAS's GEMM, which has no activation quantization to save
    most = inkling.QKV_ROWS if scale is not None else inkling.GEMV_ROWS
    if flat.dtype != torch.bfloat16 or not flat.is_contiguous() or flat.data_ptr() % 16 or not 0 < rows <= most:
        return None
    scales = None if scale is None else scale.reshape(1)
    gemv = rows <= inkling.GEMV_ROWS and k % 16 == 0 and k * weight.element_size() <= inkling.gemv_row_bytes()
    if act != fk.ACT_NONE and (gemv or scale is None):  # once here: each 2-row `gemv` block would recompute all of it
        flat, act = (torch.nn.functional.silu(flat) if act == fk.ACT_SILU else fk.silu_mul(flat)), fk.ACT_NONE
    if gemv:
        return inkling.gemv(flat, weight, scales=scales)
    if rows > inkling.GEMV_ROWS and k % 256 == 0:
        return inkling.qkv(flat, weight, scales=scales, splits=inkling.qkv_splits(weight.shape[0], k, flat.device), act=act)
    return None


@dataclass
class Adapter:
    """A low-rank update of a projection: y += scale * (x @ a^T) @ b^T, in BF16 on the projection's input after its
    activation (the input its matrix reads). Its owner updates `a` and `b` in place: captured CUDA graphs read them."""
    a: torch.Tensor  # [rank, K] bf16
    b: torch.Tensor  # [N, rank] bf16
    scale: float = 1.0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return ((x @ self.a.T) * self.scale) @ self.b.T


@dataclass
class Nvfp4Copy:
    """A trunk matrix in NVFP4: packed for the few-row tensor-core kernel and, unless an FP8 copy serves the wide calls
    (the lm_head), in the layout flashinfer's GEMM reads."""
    pack: torch.Tensor  # E2M1 codes in kernels/nvfp4_tc.py's order
    pack_sf: torch.Tensor  # their E4M3 block scales
    inv_scale: torch.Tensor  # [1] fp32, 1 / global weight scale
    shape: tuple[int, int]  # (N, K)
    codes: torch.Tensor | None = None  # [N, K/2] uint8
    codes_sf: torch.Tensor | None = None  # swizzled block scales

    @staticmethod
    def fits(n: int, k: int) -> bool:
        """The large matrices whose shape both kernels take; the others stay FP8."""
        return n >= 1024 and k >= 512 and n % 128 == 0 and k % 512 == 0

    @property
    def bytes(self) -> int:  # what a decode token streams
        return self.pack.numel() + self.pack_sf.numel()

    def small(self, x: torch.Tensor) -> torch.Tensor:
        from hibana.kernels.nvfp4_tc import nvfp4_w4a16_tc
        return nvfp4_w4a16_tc(x, self.pack, self.pack_sf, self.inv_scale, self.shape[0])

    def wide(self, x: torch.Tensor) -> torch.Tensor:
        from flashinfer import mm_fp4
        from hibana.kernels.nvfp4_quant import nvfp4_dynamic_scale, nvfp4_quantize
        x_scale, alpha = nvfp4_dynamic_scale(x, self.inv_scale)
        x_fp4, x_sf = nvfp4_quantize(x, x_scale)
        return mm_fp4(x_fp4, self.codes.T, x_sf, self.codes_sf.T, alpha, torch.bfloat16, backend="cutlass")


@dataclass
class TrunkLinear:
    weight: torch.Tensor  # [N, K] bf16, float8_e4m3fn with `scale`, or the E2M1 codes of `nvfp4`
    scale: torch.Tensor | None = None  # [1, 1] fp32 weight scale (fp8 only)
    w3: object = None  # optional 3-bit decode copy (hibana.kernels.w3.W3Weight)
    nf12: object = None  # optional lossless 12-bit copy of a BF16 matrix, which Inkling's decode reads (hibana.kernels.nf12.Nf12)
    nvfp4: Nvfp4Copy | None = None  # HIBANA_FLASHNEXT_TRUNK=nvfp4: the matrix in NVFP4 (beside an FP8 `weight` when it has a `scale`)
    shard: Shard = REPLICATED  # which part of the checkpoint's matrix this rank holds (its 3-bit copy loads the same)
    adapter: Adapter | None = None  # a low-rank update added to every call (`attach`)
    w8a16: bool = False  # an E4M3 matrix's calls of a few rows keep BF16 activations (`small_rows`; Flash-Next's trunk)

    @classmethod
    def from_bf16(cls, weight: torch.Tensor, precision: str, shard: Shard = REPLICATED, keep_fp8: bool = False) -> "TrunkLinear":
        """`weight` is the checkpoint's whole matrix; this rank keeps its `shard`, quantized with the whole matrix's
        scale, so every rank's part is exactly its rows or columns of the single-GPU copy. `nvfp4` quantizes the parts
        `Nvfp4Copy.fits` takes and leaves the others FP8; `keep_fp8` keeps an FP8 copy for the wide calls too."""
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError("trunk projections are BF16 matrices in the checkpoint")
        if precision == "bf16":
            return cls(shard(weight).contiguous(), shard=shard)
        nvfp4 = None
        if precision == "nvfp4":
            part, precision = shard(weight).contiguous(), "fp8"
            if Nvfp4Copy.fits(*part.shape) and part.is_cuda:
                from hibana.kernels.nvfp4_tc import pack_weight_mma
                w_scale = (2688.0 / weight.float().abs().amax().clamp_min(1e-12)).reshape(1)
                codes, codes_sf, pack, pack_sf = pack_weight_mma(part, w_scale)
                nvfp4 = Nvfp4Copy(pack, pack_sf, 1.0 / w_scale, tuple(part.shape))
                if not keep_fp8:
                    nvfp4.codes, nvfp4.codes_sf = codes, codes_sf
                    return cls(codes, nvfp4=nvfp4, shard=shard)
        if precision != "fp8":
            raise ValueError(f"unknown trunk precision {precision!r}")
        scale = (weight.float().abs().amax() / FP8_MAX).clamp_min(1e-12).reshape(1, 1)
        packed = (shard(weight).float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return cls(packed.contiguous(), scale, nvfp4=nvfp4, shard=shard)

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
        return cls.from_bf16(weight, precision, shard, keep_fp8)

    @property
    def out_features(self) -> int:
        return self.nvfp4.shape[0] if self.nvfp4 is not None else self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.nvfp4.shape[1] if self.nvfp4 is not None else self.weight.shape[1]

    @property
    def bytes(self) -> int:
        copy = next((c for c in (self.w3, self.nf12, self.nvfp4) if c is not None), None)
        return copy.bytes if copy is not None else self.weight.numel() * self.weight.element_size()

    def dequantize(self) -> torch.Tensor:
        if self.weight.dtype == torch.uint8:
            raise ValueError("an NVFP4 trunk matrix has no FP8 or BF16 copy to dequantize")
        return self.weight.float() * self.scale.float() if self.scale is not None else self.weight.float()

    def attach(self, adapter: Adapter | None) -> None:
        """Add `adapter` (whole: `a` [rank, K], `b` [N, rank] of the checkpoint's matrix) to every call, or remove it
        (None). This rank keeps its part, as the weight does: b's output rows (column parallel) or a's input columns
        (row parallel, whose partial sum the model all-reduces with the projection's)."""
        if adapter is None:
            self.adapter = None
            return
        a, b = self.shard.cols(adapter.a), self.shard.rows(adapter.b)
        if a.shape[1] != self.in_features or b.shape[0] != self.out_features or a.shape[0] != b.shape[1]:
            raise ValueError(f"adapter {tuple(adapter.a.shape)} x {tuple(adapter.b.shape)} does not fit a "
                             f"{self.out_features} x {self.in_features} projection part")
        self.adapter = Adapter(a, b, adapter.scale)

    def _uses_w3(self, rows: int) -> bool:
        if self.w3 is None:
            return False
        from hibana.kernels import w3
        return rows <= w3.NARROW_ROWS  # Flash-Next's trunk keeps the narrow kernel's 64 rows (the wide kernel is the 27B's)

    def __call__(self, x: torch.Tensor, act: int = 0, amax_parts: torch.Tensor | None = None) -> torch.Tensor:
        """y = act(x) @ W^T, plus the adapter's update of act(x) when one is attached. `act` (`flashnext_fused.ACT_*`)
        applies SiLU, or SiLU-mul to a [gate | up] input of twice the width, inside the FP8 quantization where it can
        (the BF16 activation is then never written); `amax_parts`: per-block maxima of |x| its producer computed
        (`grouped_gemma_rms(..., amax=True)`), which let the FP8 path quantize many rows in parallel. Either way the
        projection is bitwise the unfused chain's (with `w8a16`, the act and then `gemv` or `qkv` for a few rows)."""
        out = self._project(x, act, amax_parts)
        if self.adapter is None:
            return out
        from hibana.kernels import flashnext_fused as fk
        if act == fk.ACT_SILU:
            x = torch.nn.functional.silu(x)
        elif act == fk.ACT_SILU_MUL:
            x = fk.silu_mul(x.reshape(-1, x.shape[-1]).contiguous()).reshape(*x.shape[:-1], -1)
        return out + self.adapter(x)

    def _project(self, x: torch.Tensor, act: int, amax_parts: torch.Tensor | None) -> torch.Tensor:
        from hibana.kernels import flashnext_fused as fk
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        k = self.in_features
        if self.nvfp4 is not None and not self._uses_w3(rows) and (rows <= NVFP4_ROWS or self.scale is None):
            if act == fk.ACT_SILU:
                flat = torch.nn.functional.silu(flat)
            elif act == fk.ACT_SILU_MUL:
                flat = fk.silu_mul(flat)
            flat = flat.contiguous()
            out = self.nvfp4.small(flat) if rows <= NVFP4_ROWS else self.nvfp4.wide(flat)
            return out.reshape(*x.shape[:-1], self.out_features)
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
            if self.scale is None:
                out = flat @ self.weight.T
            else:
                from hibana.kernels import w3
                out = w3.w3_linear(flat.contiguous(), self.w3)
            return out.reshape(*x.shape[:-1], self.out_features)
        flat = flat.contiguous()
        out = small_rows(flat, self.weight, self.scale, act) if self.w8a16 else None
        if out is not None:
            return out.reshape(*x.shape[:-1], self.out_features)
        if rows <= GEMV_MAX_ROWS and k % 512 == 0 and k <= 8192:  # the CUDA GEMV kernel's shape rule
            # decode rows: the GEMV quantizes its input itself (one launch; the bits of quant_fp8_small + fp8_gemv_cuda)
            from hibana.kernels.fp8_gemv_cuda import fp8_gemv_quant_cuda
            if act == fk.ACT_SILU:
                flat = torch.nn.functional.silu(flat)
            elif act == fk.ACT_SILU_MUL:
                flat = fk.silu_mul(flat)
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
