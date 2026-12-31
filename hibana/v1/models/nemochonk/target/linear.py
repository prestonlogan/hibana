"""Projections: MXFP8 as published, and BF16 with the packed copies the writing steps read.

Prompt batches run the published format on the tensor cores. The writing steps, a few rows at a time, are bound by the
bytes read per row, so they read a smaller copy where one exists (PORTS.md lists which matrix has which copy).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.engine.config import current
from hibana.kernels import nf12, w3
from hibana.kernels.mxfp8 import Mxfp8Linear
from hibana.v1.models.nemochonk.target.kernels import mxfp8_gemv, nemochonk_ops, nf11, q8g32_asym
from hibana.weights.mistral import quantize_weight_to_mxfp8

DECODE_ROWS = 8  # the largest call the packed copies serve; more rows go to the tensor cores
# The output head's 2-bit first pass: rows it serves, leading columns it reads, candidates rescored in BF16
HEAD_ROWS, HEAD_COLUMNS, HEAD_CANDIDATES = 16, 2048, 256

_REQUANTIZED: dict[Path, tuple[object, frozenset[str]]] = {}


def requantized(kind: str, name: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GPTQ copy of one matrix, (codes, scales), or None when no copies are configured or it has none.

    `HIBANA_NEMOCHONK_REQUANT_DIR` holds gdp5.safetensors (5-bit recurrent projections, by block) and mxfp6.safetensors
    (6-bit feed-forward and attention projections, by checkpoint name)."""
    root = current().nemochonk_requant_dir
    if not root:
        return None
    path = Path(root).expanduser() / f"{kind}.safetensors"
    if path not in _REQUANTIZED:
        from safetensors import safe_open
        f = safe_open(path, framework="pt", device="cpu")
        _REQUANTIZED[path] = (f, frozenset(f.keys()))
    f, keys = _REQUANTIZED[path]
    codes, scales = ("p5", "sz5") if kind == "gdp5" else ("p6", "p6_exp")
    if f"{name}.{codes}" not in keys:
        return None
    return tuple(f.get_tensor(f"{name}.{k}").to(device).contiguous() for k in (codes, scales))


def requantized_identity() -> dict[str, str]:
    """Which copies serve: a digest of each file's header, its tensors' names, shapes and provenance."""
    root, found = current().nemochonk_requant_dir, {}
    for kind in ("gdp5", "mxfp6") if root else ():
        with open(Path(root).expanduser() / f"{kind}.safetensors", "rb") as f:
            found[kind] = hashlib.sha256(f.read(int.from_bytes(f.read(8), "little"))).hexdigest()[:16]
    return found


class MxFp8Linear:
    """A published MXFP8 matrix, with an optional smaller copy for the writing steps."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        self.fp8 = Mxfp8Linear(weight=weight.contiguous(), weight_scale=scale.contiguous())
        self.six_bit: tuple[torch.Tensor, torch.Tensor] | None = None
        self.four_bit: tuple[torch.Tensor, torch.Tensor] | None = None
        self.by_column: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def load(cls, w, prefixes: list[str], device: torch.device) -> "MxFp8Linear":
        parts = [quantize_weight_to_mxfp8(w.get(f"{p}.weight").to(device), w.get(f"{p}.qscale_weight").to(device)) for p in prefixes]
        out = cls(torch.cat([q for q, _ in parts]), torch.cat([s for _, s in parts]))
        out.six_bit = requantized("mxfp6", prefixes[0], device)  # one copy of the joined matrix, by its first part's name
        if out.six_bit is not None and out.six_bit[0].shape[0] != out.out_features:
            raise ValueError(f"the 6-bit copy of {prefixes[0]} has {out.six_bit[0].shape[0]} rows, not {out.out_features}")
        return out

    def add_four_bit(self) -> None:
        """A 4-bit copy: the drafter's projections only, whose errors cost acceptance and never change the output."""
        self.four_bit = q8g32_asym.pack4(self.fp8.dequantize().to(torch.bfloat16))
        self.six_bit = None

    def add_by_column(self) -> None:
        """The same values stored by input column, so the kernel skips the columns whose activation is zero."""
        self.by_column = (self.fp8.weight.view(torch.uint8).t().contiguous(), self.fp8.weight_scale.t().contiguous())

    @property
    def out_features(self) -> int:
        return self.fp8.out_features

    @property
    def in_features(self) -> int:
        return self.fp8.in_features

    @property
    def bytes(self) -> int:
        copies = [t for pair in (self.six_bit, self.four_bit, self.by_column) if pair is not None for t in pair]
        return self.fp8.bytes + sum(t.numel() * t.element_size() for t in copies)

    def dequantize(self) -> torch.Tensor:
        return self.fp8.dequantize()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        if not 0 < flat.shape[0] <= DECODE_ROWS:
            return self.fp8(x)
        if self.four_bit is not None:
            out = q8g32_asym.gemv4(flat, *self.four_bit)
        elif self.six_bit is not None:
            out = mxfp8_gemv.gemv6(flat, *self.six_bit)
        elif self.by_column is not None:
            out = mxfp8_gemv.sparse_col(flat, *self.by_column)
        else:
            out = mxfp8_gemv.gemv(flat, self.fp8.weight, self.fp8.weight_scale)
        return out.reshape(*x.shape[:-1], self.out_features)

    def forward_relu2(self, x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
        """The projection and the clamped squared ReLU after it."""
        flat = x.reshape(-1, x.shape[-1])
        if not 0 < flat.shape[0] <= DECODE_ROWS:
            return self.fp8.forward_relu2(x, clamp_scale=clamp_scale)
        if self.four_bit is not None:
            out = q8g32_asym.gemv4_relu2(flat, *self.four_bit, clamp_scale)
        elif self.six_bit is not None:
            out = mxfp8_gemv.gemv6_relu2(flat, *self.six_bit, clamp_scale)
        else:
            out = mxfp8_gemv.gemv_relu2(flat, self.fp8.weight, self.fp8.weight_scale, clamp_scale)
        return out.reshape(*x.shape[:-1], self.out_features)


class Bf16Linear:
    """A published BF16 matrix, with at most one packed copy for the writing steps."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight.contiguous()
        self.asym: q8g32_asym.Q8G32Asym | None = None  # 8-bit (or 5-bit) groups of 32 with their own range
        self.nf11: nf11.Nf11 | None = None  # lossless
        self.nf12: nf12.Nf12 | None = None  # lossless
        self.first_pass: w3.W3Weight | None = None  # the output head's 2-bit shortlist

    @classmethod
    def load(cls, w, names: list[str], device: torch.device) -> "Bf16Linear":
        return cls(torch.cat([w.get(n).to(device) for n in names]))

    def add_lossless(self) -> "Bf16Linear":
        """An 11-bit copy, or a 12-bit one for the widths the 11-bit kernel does not take."""
        if self.in_features % nf11.SEGMENT == 0:
            self.nf11 = nf11.pack(self.weight)
        elif self.in_features % nf12.CHUNK == 0:
            self.nf12 = nf12.copy(self.weight)
        return self

    def add_asymmetric(self, *, exact_rows: int = 0, five_bit: tuple[torch.Tensor, torch.Tensor] | None = None) -> "Bf16Linear":
        """An 8-bit copy whose last `exact_rows` rows stay BF16; `five_bit` serves instead of it."""
        self.asym = q8g32_asym.pack(self.weight, exact_rows, five_bit)
        return self

    def add_first_pass(self) -> "Bf16Linear":
        """The output head's shortlist: 2-bit scores over the leading columns pick the rows computed in BF16."""
        self.first_pass = w3.pack(self.weight[:, :HEAD_COLUMNS], "lloyd2", fit_scales=True)
        return self

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def bytes(self) -> int:
        return self.weight.numel() * 2 + sum(c.bytes for c in (self.asym, self.nf11, self.nf12, self.first_pass) if c is not None)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        out = self._packed(flat) if flat.shape[0] else None
        if out is None:
            out = F.linear(flat, self.weight)
        return out.reshape(*x.shape[:-1], self.out_features)

    def shortlist(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The output head's HEAD_CANDIDATES best tokens of each row, ascending, and their BF16 logits. One more column
        stands for every other token: an id past the vocabulary at -inf."""
        first = [w3.w3_linear(rows[:, :HEAD_COLUMNS].contiguous(), self.first_pass).topk(HEAD_CANDIDATES, dim=-1).indices
                 for rows in x.split(HEAD_ROWS)]
        ids = torch.cat(first).sort(dim=-1).values
        logits = nemochonk_ops.bf16_gather_dot(x, self.weight, ids).to(x.dtype)
        return F.pad(ids, (0, 1), value=self.out_features), F.pad(logits, (0, 1), value=float("-inf"))

    def dense(self, ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """A shortlist as logits over the vocabulary, -inf outside it."""
        out = torch.full((ids.shape[0], self.out_features), float("-inf"), dtype=logits.dtype, device=ids.device)
        return out.scatter_(1, ids[:, :-1], logits[:, :-1])

    def _packed(self, x: torch.Tensor) -> torch.Tensor | None:
        rows = x.shape[0]
        if self.asym is not None and rows <= q8g32_asym.MAX_ROWS:
            return q8g32_asym.gemv(x, self.asym)
        if self.first_pass is not None and rows <= HEAD_ROWS:
            return self.dense(*self.shortlist(x))
        if self.nf11 is not None and rows <= nf11.MAX_ROWS:
            return nf11.gemv(x, self.nf11)
        if self.nf12 is not None and rows <= nf12.MAX_ROWS:
            return nf12.nf12_linear(x, self.nf12)
        return None
