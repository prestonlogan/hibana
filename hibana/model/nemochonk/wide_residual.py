"""Wide residual streams (3 x hidden_size BF16) and RMSNorm helpers for NemoChonk."""

from __future__ import annotations

import torch
import torch.nn as nn

from hibana.kernels.wide_residual import rms_norm_cuda, wide_read_norm, wide_write_read_norm
from hibana.model.nemochonk.config import NUM_RESIDUAL_STREAMS, WIDE_RESIDUAL_MAX_FORGET


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """FP32-reduction RMSNorm returning `x.dtype` (vectorized CUDA for BF16 `D % 8 == 0`, else FP32 fallback)."""
    if (
        x.is_cuda and weight.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        and x.ndim >= 1 and x.shape[-1] > 0 and x.shape[-1] % 8 == 0 and x.stride(-1) == 1
        and weight.numel() == x.shape[-1]
    ):
        return rms_norm_cuda(x, weight, eps=eps)
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


class WideResidualConnection(nn.Module):
    """Per-sublayer wide-residual reader + writer with 3 streams."""

    def __init__(self, num_streams: int = NUM_RESIDUAL_STREAMS, max_forget: float = WIDE_RESIDUAL_MAX_FORGET):
        super().__init__()
        self.num_streams = num_streams
        self.max_forget = float(max_forget)
        self.read_logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32), requires_grad=False)
        self.write_logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32), requires_grad=False)
        self.retention_logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32), requires_grad=False)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        d = streams.shape[-1] // self.num_streams
        factors = torch.sigmoid(self.read_logits.float()).to(streams.dtype).float()
        return (streams.view(-1, self.num_streams, d).float() * factors[None, :, None]).sum(dim=1).to(streams.dtype)

    def write_and_read_norm(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        read_logits1: torch.Tensor,
        weight1: torch.Tensor,
        *,
        eps1: float = 1e-5,
        quantize1: bool | str = False,
        store_normed1: bool = True,
        read_logits2: torch.Tensor | None = None,
        weight2: torch.Tensor | None = None,
        eps2: float = 1e-5,
        quantize2: bool | str = False,
        store_normed2: bool = True,
        extra_update: torch.Tensor | None = None,
        swizzle_scales: bool = True,
        inplace_write: bool = False,
    ):
        return wide_write_read_norm(
            streams, read_logits1, weight1, eps1=eps1, update=update, extra_update=extra_update,
            write_logit=self.write_logits, retention_logit=self.retention_logits, max_forget=self.max_forget,
            store_normed1=store_normed1, quantize1=quantize1,
            read_logit2=read_logits2, weight2=weight2, eps2=eps2, store_normed2=store_normed2, quantize2=quantize2,
            swizzle_scales=swizzle_scales, inplace_write=inplace_write,
        )


class WideResidualReadout(nn.Module):
    """Read-only wide-residual combiner (used for shortcut_moe_reader and wide_residual_readout)."""

    def __init__(self, num_streams: int = NUM_RESIDUAL_STREAMS):
        super().__init__()
        self.num_streams = num_streams
        self.logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32), requires_grad=False)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        d = streams.shape[-1] // self.num_streams
        factors = torch.sigmoid(self.logits.float()).to(streams.dtype).float()
        return (streams.view(-1, self.num_streams, d).float() * factors[None, :, None]).sum(dim=1).to(streams.dtype)

    def read_normed(self, streams: torch.Tensor, norm_weight: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
        return wide_read_norm(streams, self.logits, norm_weight, eps=eps, quantize=False)
