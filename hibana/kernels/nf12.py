# SPDX-License-Identifier: Apache-2.0
"""NyoomFloat12 (NF12): a BF16 matrix stored losslessly in 12 bits a value, for decode's bandwidth-bound reads.

The format of Liberman et al., "NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight Compression",
written from the paper. Trained weights use few exponents: times one power of two 2^s a matrix, almost every
value has an exponent field in 112..127, whose upper four bits are 0111. Those bits are not stored. Of a value's 16
bits (sign, E7..E0, M6..M0) the low byte (E0, M6..M0) is kept as it is; the sign and E3..E1 of two neighbouring values
share one meta byte: the odd value's at their BF16 places (bit 7, bits 2..0), the even value's in the places the
dropped prefix leaves (bit 6, bits 5..3). Eight values, a group, take 12 bytes instead of 16: 4 meta bytes and 8 low
bytes. A group with a value outside the window is an escape: its meta bytes are zero, its first four low bytes index
the matrix's side buffer, and the buffer holds its eight values (times 2^s) as they were. A group whose meta bytes
come out zero by themselves (eight positive values in the window's lowest two exponents) is stored the same way, and
so are the all-zero groups of padding rows, which share one entry.

Layout, for `csrc/nf12_gemm.cu` (`gemv` and `qkv`, or the unified `nf12_linear` dispatch): a row is K / 256 chunks
of 384 bytes, a chunk the 32 groups a warp reads: their meta words (128 bytes, lane l's at 4l), then their low bytes
(256 bytes, lane l's at 128 + 8l). The kernel rebuilds the BF16 values in registers and multiplies its sums by 2^-s, so
its output is the BF16 matrix's bit for bit (for M <= 24, matching `kernels.inkling` bit for bit), from three quarters
of the bytes.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "nf12_gemm.cu"
CHUNK = 256  # values a chunk
WINDOW = 112  # the stored exponent fields are 112..127
SLICE = 1 << 24  # values a pass holds at a time
GEMV_ROWS = 4  # rows `gemv` stages in a launch
QKV_ROWS = 48  # rows `qkv` takes on tensor cores (NT = 1..6 eight-row groups)
MAX_ROWS = QKV_ROWS  # largest decode/verify row count `nf12_linear` handles


@dataclass
class Nf12:
    packed: torch.Tensor  # uint8 [N, 3K / 2]
    escapes: torch.Tensor  # int16 [E >= 1, 8]: the escaped groups' values times 2^s, as BF16 bits
    scales: torch.Tensor  # FP32 [segments]: 2^-s of each stacked matrix
    shifts: tuple[int, ...]  # s of each stacked matrix
    parts: tuple[int, ...]  # rows of each stacked matrix
    in_features: int

    @property
    def out_features(self) -> int:
        return self.packed.shape[0]

    @property
    def bytes(self) -> int:
        return self.packed.numel() + self.escapes.numel() * 2

    @property
    def bounds(self) -> tuple[int, int]:
        """The kernels' `first` and `second`: the rows where the second and third stacked matrices start (N for none)."""
        return (*accumulate(self.parts[:-1]), self.out_features, self.out_features)[:2]


def _bits(weight: torch.Tensor) -> torch.Tensor:
    return weight.view(torch.int16).to(torch.int32) & 0xFFFF


def _slices(rows: int, k: int):
    step = max(1, SLICE // k)
    return ((i, min(rows, i + step)) for i in range(0, rows, step))


def _shift(weight: torch.Tensor) -> int:
    """The s that leaves the fewest escaped groups: exponent fields 112 - s .. 127 - s are the window."""
    k = weight.shape[1]
    groups = torch.zeros(65536, dtype=torch.int64, device=weight.device)  # by (least, greatest) exponent field
    positive = torch.zeros_like(groups)  # the same, groups of eight positive values
    values = torch.zeros(256, dtype=torch.int64, device=weight.device)
    for a, b in _slices(weight.shape[0], k):
        bits = _bits(weight[a:b]).view(-1, 8)
        e = (bits >> 7) & 0xFF
        if bool(((e == 0) & ((bits & 0x7F) != 0)).any()):
            raise ValueError("NF12 moves exponents: a subnormal value has none to move")
        key = (e.amin(1) * 256 + e.amax(1)).to(torch.int64)
        groups += torch.bincount(key, minlength=65536)
        positive += torch.bincount(key[(bits < 0x8000).all(1)], minlength=65536)
        values += torch.bincount(e.flatten().to(torch.int64), minlength=256)
    groups, positive = groups.view(256, 256).cpu(), positive.view(256, 256).cpu()
    used = values[1:].nonzero().flatten() + 1  # zeros keep their field
    if used.numel() == 0:
        return 0
    low, high = int(used[0]), int(used[-1])
    best = None
    for start in range(1, 240):
        s = WINDOW - start
        if low + s < 1 or high + s > 254:  # a shifted value must stay a normal BF16
            continue
        escaped = int(groups.sum() - groups[start:, :start + 16].sum() + positive[start:, :start + 2].sum())
        if best is None or escaped < best[0]:
            best = (escaped, s)
    if best is None:
        raise ValueError("no power-of-two scale keeps this matrix's values in BF16's range")
    return best[1]


def _shifted(bits: torch.Tensor, s: int) -> torch.Tensor:
    """BF16 bits of the values times 2^s (zeros stay zeros)."""
    e = (bits >> 7) & 0xFF
    return torch.where(e == 0, bits, (bits & ~(0xFF << 7)) | ((e + s) << 7))


def pack(weight: torch.Tensor, parts: tuple[int, ...] | None = None) -> Nf12:
    """weight [N, K] BF16, K a multiple of 256, or matrices of `parts` rows stacked: each gets its own scale, and the
    kernel reads them as `gemv`'s segments. Raises ValueError for a matrix NF12 cannot hold."""
    n, k = weight.shape
    parts = (n,) if parts is None else tuple(parts)
    if weight.dtype != torch.bfloat16 or k % CHUNK or sum(parts) != n or not 1 <= len(parts) <= 3:
        raise ValueError("NF12 packs BF16 matrices [N, K] with K a multiple of 256, at most three stacked")
    packed = torch.empty((n, k // CHUNK, 384), dtype=torch.uint8, device=weight.device)
    escapes, shifts, count, zero_slot, row = [], [], 0, None, 0
    for rows in parts:
        s = _shift(weight[row:row + rows])
        shifts.append(s)
        for a, b in _slices(rows, k):
            sh = _shifted(_bits(weight[row + a:row + b]), s).view(-1, 8)
            hi, lo = sh >> 8, sh & 0xFF
            even, odd = hi[:, 0::2], hi[:, 1::2]
            meta = (odd & 0x87) | ((even & 0x80) >> 1) | ((even & 0x07) << 3)
            escaped = (((hi >> 3) & 0xF) != 0b0111).any(1) | (meta == 0).all(1)
            zero = (sh == 0).all(1)
            index = torch.zeros(sh.shape[0], dtype=torch.int64, device=weight.device)
            if bool(zero.any()):
                if zero_slot is None:
                    zero_slot, count = count, count + 1
                    escapes.append(sh.new_zeros((1, 8)))
                index[zero] = zero_slot
            own = escaped & ~zero
            index[own] = count + torch.arange(int(own.sum()), device=weight.device)
            count += int(own.sum())
            escapes.append(sh[own])
            slot = torch.stack([index & 0xFF, (index >> 8) & 0xFF, (index >> 16) & 0xFF, (index >> 24) & 0xFF,
                                *(torch.zeros_like(index),) * 4], dim=1)
            meta = torch.where(escaped[:, None], torch.zeros_like(meta), meta)
            lo = torch.where(escaped[:, None], slot.to(lo.dtype), lo)
            out = packed[row + a:row + b]
            out[:, :, :128] = meta.to(torch.uint8).view(b - a, k // CHUNK, 128)
            out[:, :, 128:] = lo.to(torch.uint8).view(b - a, k // CHUNK, 256)
        row += rows
    table = torch.cat(escapes).to(torch.int16) if count else torch.zeros((1, 8), dtype=torch.int16, device=weight.device)
    scales = torch.tensor([2.0 ** -s for s in shifts], dtype=torch.float32, device=weight.device)
    return Nf12(packed.view(n, 3 * k // 2), table.contiguous(), scales, tuple(shifts), parts, k)


def unpack(nf12: Nf12) -> torch.Tensor:
    """The BF16 matrix `pack` was given, rebuilt with the kernel's arithmetic."""
    n, k = nf12.out_features, nf12.in_features
    out = torch.empty((n, k), dtype=torch.bfloat16, device=nf12.packed.device)
    packed = nf12.packed.view(n, k // CHUNK, 384)
    table = nf12.escapes.to(torch.int32) & 0xFFFF
    row = 0
    for rows, s in zip(nf12.parts, nf12.shifts):
        for a, b in _slices(rows, k):
            chunk = packed[row + a:row + b].to(torch.int32)
            meta, lo = chunk[:, :, :128].reshape(-1, 4), chunk[:, :, 128:].reshape(-1, 8)
            odd = (meta & 0x87) | 0x38
            even = ((meta << 1) & 0x80) | ((meta >> 3) & 0x07) | 0x38
            sh = torch.empty_like(lo)
            sh[:, 0::2] = (even << 8) | lo[:, 0::2]
            sh[:, 1::2] = (odd << 8) | lo[:, 1::2]
            escaped = (meta == 0).all(1)
            index = lo[:, 0] | (lo[:, 1] << 8) | (lo[:, 2] << 16) | (lo[:, 3] << 24)
            sh = torch.where(escaped[:, None], table[torch.where(escaped, index, torch.zeros_like(index)).to(torch.int64)], sh)
            bits = _shifted(sh, -s)
            out[row + a:row + b] = torch.where(bits >= 0x8000, bits - 0x10000, bits).to(torch.int16).view(b - a, k).view(torch.bfloat16)
        row += rows
    return out


def checked(weight: torch.Tensor, parts: tuple[int, ...] | None = None) -> Nf12:
    """`pack`, refusing a copy that does not decode to the matrix bit for bit."""
    nf12 = pack(weight, parts)
    if not torch.equal(unpack(nf12).view(torch.int16), weight.view(torch.int16)):
        raise RuntimeError("the NF12 copy does not decode to its BF16 matrix")
    return nf12


def copy(weight: torch.Tensor, parts: tuple[int, ...] | None = None) -> Nf12 | None:
    """`checked`, or None (with a warning) for a matrix NF12 cannot hold, whose calls then read the BF16 matrix."""
    try:
        return checked(weight, parts)
    except ValueError as exc:
        warnings.warn(f"no NF12 copy of a {tuple(weight.shape)} matrix ({exc}): its decode calls read the BF16 matrix")
        return None


@lru_cache(maxsize=1)
def _module():
    from hibana.kernels.jit import load

    from hibana.hardware.gb10 import build_tag
    tag = build_tag()
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_nf12_gemm_{revision}_{tag}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


def gemv_row_bytes() -> int:
    """The longest BF16 matrix row `gemv` takes, in bytes (its warps a row times the bytes each loads)."""
    return _module().GEMV_ROW_BYTES


_qkv_split: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=None)
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def qkv_splits(n: int, k: int, device: torch.device | None = None) -> int:
    """The K slices `qkv` splits an [n, k] NF12 matrix into: none when its 32-row output tiles fill the SMs, else the
    most that divide k's 256-column steps while tiles times slices stay one wave of two blocks an SM. A function of
    the matrix and the device's SM count, not of M, so a row's bits do not depend on the call's other rows."""
    tiles, steps = -(-n // 32), k // CHUNK
    sms = _sm_count(torch.cuda.current_device() if device is None or device.index is None else device.index)
    if tiles >= sms:
        return 1
    return max(d for d in range(1, steps + 1) if steps % d == 0 and tiles * d <= 2 * sms)


def gemv(x: torch.Tensor, weight: Nf12, *, out_fp32: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    """x [M, K] or [S, M, K] BF16 (1 <= M <= GEMV_ROWS) and an NF12 copy -> x @ weight.T, BF16 (or FP32) [M, N],
    accumulated in FP32: the BF16 matrix's result bit for bit, from three quarters of the bytes."""
    return _module().gemv(x, weight.packed, *weight.bounds, weight.scales, weight.escapes, bool(out_fp32), out)


def qkv(x: torch.Tensor, weight: Nf12, *, splits: int = 1, out_fp32: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    """Tensor-core NF12 projection for up to QKV_ROWS (48) rows: x [M, K] or [S, M, K] BF16 and an NF12 copy of one
    to three stacked matrices (K a multiple of 256) -> BF16 (or FP32) [M, N]. A single matrix may split K in `splits`
    slices (`qkv_splits`; a row's bits depend on it, not on M), reduced through a per-device workspace."""
    if splits == 1:
        return _module().qkv(x, weight.packed, *weight.bounds, weight.scales, weight.escapes, 1,
                             x.new_empty(0, dtype=torch.float32), x.new_empty(0, dtype=torch.int32), bool(out_fp32), out)
    rows, n = x.shape[-2], weight.out_features
    need_ws = max(1 << 20, splits * rows * n)
    need_done = max(512, (n + 31) // 32)
    split = _qkv_split.get(x.device)
    if split is None or split[0].numel() < need_ws or split[1].numel() < need_done:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("qkv's split workspace is allocated by an eager call: make one before capturing a graph")
        split = _qkv_split[x.device] = (torch.empty(need_ws, dtype=torch.float32, device=x.device),
                                        torch.zeros(need_done, dtype=torch.int32, device=x.device))
    return _module().qkv(x, weight.packed, *weight.bounds, weight.scales, weight.escapes, splits, *split, bool(out_fp32), out)


def nf12_linear(x: torch.Tensor, weight: Nf12, *, splits: int = 1, out_fp32: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    """Unified NF12 decode/verify projection (`1 <= M <= MAX_ROWS`): dispatches `M <= GEMV_ROWS` (within
    `gemv_row_bytes()`) to `gemv` and wider calls up to `QKV_ROWS` (48) to tensor-core `qkv`."""
    rows, k = x.shape[-2], x.shape[-1]
    if 1 <= rows <= GEMV_ROWS and k * 2 <= gemv_row_bytes():
        return gemv(x, weight, out_fp32=out_fp32, out=out)
    return qkv(x, weight, splits=splits, out_fp32=out_fp32, out=out)
