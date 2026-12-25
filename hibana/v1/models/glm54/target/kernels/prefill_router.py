"""Exact 512-token GB10 GLM-5.4 prefill routing on the qualified PyTorch build."""

from __future__ import annotations

import hashlib
from copy import copy
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.v1.models.glm54.target import attention, layer
from hibana.v1.models.glm54.target.kernels.gate import select

_SOURCE = Path(__file__).with_name("csrc") / "prefill_router.cu"
ROWS = 512


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("GLM54_PREFILL_ROUTER=simt requires GB10 (SM121)")
    rev = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    # The divisor, epsilon addition and twelve FP32 partial sums must keep
    # their separate rounding points. Do not enable fast math.
    return load(
        name=f"glm54_prefill_router_{abi_tag()}_{rev}_sm121a",
        sources=sources([_SOURCE]),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_121a,code=sm_121a"],
    )


@lru_cache(maxsize=4)
@torch.inference_mode()
def checked(device: torch.device):
    """Fail early if this cuBLAS or ATen dispatch uses a different reduction."""
    if torch.cuda.get_device_capability(device) != (12, 1) or torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("GLM54_PREFILL_ROUTER=simt needs SM121 with TF32 disabled")
    op = module()
    rng = torch.Generator(device=device).manual_seed(160024)

    def sample(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=rng)

    x, attn = sample(ROWS, 6144), sample(ROWS, 6144)
    post, weight = sample(6144), sample(256, 6144).float()
    reference = x + attn
    h = F.rms_norm(reference, (6144,), post, 1.0e-5)
    logits = F.linear(h.float(), weight)
    dest = torch.empty_like(h)
    residual, scores = op.prepare(x, attn, post, weight, dest)
    for expected, got in ((reference, residual), (h, dest), (logits, scores)):
        if not torch.equal(expected.view(torch.uint8), got.view(torch.uint8)):
            raise RuntimeError("GB10 prefill projection or RMSNorm changed. Use GLM54_PREFILL_ROUTER=torch")
    return op


class PrefillRouter:
    """Use the FP32 gate directly or expand one layer from its packed BF16 source."""

    def __init__(self, post, matrix, bias):
        if not self.active:
            raise ValueError("SIMT prefill requires GLM54_GATE=triton and GLM54_ELEMENTWISE=triton")
        self.post = post
        self._matrix = matrix
        self.bias = bias
        self.op = checked(matrix.device)

    @property
    def matrix(self):
        if self._matrix.ndim == 2:
            return self._matrix
        from hibana.v1.models.glm54.target.kernels.ordered_router import unpack

        return unpack(self._matrix)

    def expanded(self):
        """The short-lived group owns the conversion, never the resident layer."""
        result = copy(self)
        result._matrix = self.matrix
        return result

    @property
    def active(self):
        return layer._GATE == "triton" and attention._ELEMENTWISE == "triton"

    def select(self, h):
        if not self.active:
            return layer.router(h, self.matrix, self.bias)
        return select(self.op.scores(h, self.matrix), self.bias)

    def add_norm(self, x, update, gamma, dest):
        """Use the qualified add/RMS kernel for a following layer's projection."""
        return self.op.add_norm(x, update, gamma, dest)

    def prepare(self, x, attn, dest):
        if len(x) == ROWS and self.active:
            residual, logits = self.op.prepare(x, attn, self.post, self.matrix, dest)
            ids, weights = select(logits, self.bias)
        else:
            # A joined partial tail has a different cuBLAS split-K geometry.
            # Keep precisely the original normalization and projection width.
            residual = x + attn
            h = attention.rmsnorm(residual, self.post)
            ids, weights = layer.router(h, self.matrix, self.bias)
            dest.copy_(h)
        return residual, ids, weights
