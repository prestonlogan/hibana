"""Three-stream wide residual connections for NemoChonk-Nano with fused Triton write + read + RMSNorm."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tldevice


@triton.jit
def _rms_norm_store(
    mix, weight_ptr, out_ptr, row, cols, mask, out_row_stride, eps,
    HIDDEN_SIZE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(w.dtype).to(tl.float32)
    variance = tldevice.div_rn(tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32))
    out = (x * tldevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit
def _wide_write_read_rms_kernel(
    streams_ptr, update_ptr, extra_update_ptr,
    write_logit_ptr, retention_logit_ptr, new_streams_ptr,
    read_logit1_ptr, norm_w1_ptr, out1_ptr,
    read_logit2_ptr, norm_w2_ptr, out2_ptr,
    streams_stride, update_stride, extra_stride, out1_stride, out2_stride,
    eps, max_forget,
    NUM_STREAMS: tl.constexpr, HIDDEN_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    DO_WRITE: tl.constexpr, HAS_EXTRA: tl.constexpr, HAS_READ2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    row_ptr = streams_ptr + row * streams_stride
    if DO_WRITE:
        upd = tl.load(update_ptr + row * update_stride + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_EXTRA:
            upd += tl.load(extra_update_ptr + row * extra_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if DO_WRITE:
            w_s = tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32)) * 2.0
            ret_s = tl.fma(tl.sigmoid(-tl.load(retention_logit_ptr + s).to(tl.float32)), -max_forget, 1.0)
            x = tl.fma(upd, w_s, x.to(tl.float32) * ret_s).to(x.dtype)
            tl.store(new_streams_ptr + row * (NUM_STREAMS * HIDDEN_SIZE) + s * HIDDEN_SIZE + cols, x, mask=mask)
        l1 = tl.load(read_logit1_ptr + s).to(tl.float32)
        f1 = tldevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-l1))
        mix1 = tl.fma(f1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
        if HAS_READ2:
            l2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            f2 = tldevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-l2))
            mix2 = tl.fma(f2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
    _rms_norm_store(mix1, norm_w1_ptr, out1_ptr, row, cols, mask, out1_stride, eps, HIDDEN_SIZE)
    if HAS_READ2:
        _rms_norm_store(mix2, norm_w2_ptr, out2_ptr, row, cols, mask, out2_stride, eps, HIDDEN_SIZE)


class WideResidualReadout:
    def __init__(self, read_logit: torch.Tensor):
        self.read_logit = read_logit.float().contiguous()

    def read_normed(self, streams: torch.Tensor, norm_weight: torch.Tensor, eps: float) -> torch.Tensor:
        t = streams.shape[0]
        h = norm_weight.shape[0]
        out = torch.empty((t, h), dtype=norm_weight.dtype, device=streams.device)
        if t == 0:
            return out
        if streams.is_cuda and streams.dtype == torch.bfloat16 and h == 3072 and self.read_logit.shape[0] == 3 and norm_weight.dtype == torch.bfloat16:
            from hibana.kernels import nemochonk_ops
            nemochonk_ops.wide_write_read_rms(
                streams, streams, streams, self.read_logit, self.read_logit, streams,
                self.read_logit, norm_weight, out, self.read_logit, norm_weight, out,
                eps, 0.0, False, False, False,
            )
            return out
        block = triton.next_power_of_2(h)
        _wide_write_read_rms_kernel[(t,)](
            streams, streams, streams,
            self.read_logit, self.read_logit, streams,
            self.read_logit, norm_weight, out,
            self.read_logit, norm_weight, out,
            streams.stride(0), 0, 0, out.stride(0), 0,
            eps, 0.0,
            NUM_STREAMS=self.read_logit.shape[0], HIDDEN_SIZE=h, BLOCK_SIZE=block,
            DO_WRITE=False, HAS_EXTRA=False, HAS_READ2=False,
            num_warps=4,
        )
        return out


class WideResidualConnection:
    def __init__(self, read_logit: torch.Tensor, write_logit: torch.Tensor, retention_logit: torch.Tensor,
                 max_forget: float = 0.1):
        self.read_logit = read_logit.float().contiguous()
        self.write_logit = write_logit.float().contiguous()
        self.retention_logit = retention_logit.float().contiguous()
        self.max_forget = float(max_forget)

    def read_normed(self, streams: torch.Tensor, norm_w1: torch.Tensor, eps: float,
                    read_logit2: torch.Tensor | None = None, norm_w2: torch.Tensor | None = None):
        t, h = streams.shape[0], norm_w1.shape[0]
        out1 = torch.empty((t, h), dtype=norm_w1.dtype, device=streams.device)
        has2 = read_logit2 is not None and norm_w2 is not None
        out2 = torch.empty((t, h), dtype=norm_w2.dtype, device=streams.device) if has2 else out1
        if t == 0:
            return (out1, out2) if has2 else out1
        if streams.is_cuda and streams.dtype == torch.bfloat16 and h == 3072 and self.read_logit.shape[0] == 3 and norm_w1.dtype == torch.bfloat16:
            from hibana.kernels import nemochonk_ops
            nemochonk_ops.wide_write_read_rms(
                streams, streams, streams, self.write_logit, self.retention_logit, streams,
                self.read_logit, norm_w1, out1,
                read_logit2 if has2 else self.read_logit, norm_w2 if has2 else norm_w1, out2,
                eps, self.max_forget, False, False, has2,
            )
            return (out1, out2) if has2 else out1
        block = triton.next_power_of_2(h)
        _wide_write_read_rms_kernel[(t,)](
            streams, streams, streams,
            self.write_logit, self.retention_logit, streams,
            self.read_logit, norm_w1, out1,
            read_logit2 if has2 else self.read_logit, norm_w2 if has2 else norm_w1, out2,
            streams.stride(0), 0, 0, out1.stride(0), out2.stride(0) if has2 else 0,
            eps, self.max_forget,
            NUM_STREAMS=self.read_logit.shape[0], HIDDEN_SIZE=h, BLOCK_SIZE=block,
            DO_WRITE=False, HAS_EXTRA=False, HAS_READ2=has2,
            num_warps=4,
        )
        return (out1, out2) if has2 else out1

    def write_and_read(self, streams: torch.Tensor, update: torch.Tensor,
                       next_read1: torch.Tensor, next_norm1: torch.Tensor, eps: float,
                       *, extra_update: torch.Tensor | None = None,
                       next_read2: torch.Tensor | None = None, next_norm2: torch.Tensor | None = None,
                       inplace: bool = False):
        t, h = streams.shape[0], next_norm1.shape[0]
        new_streams = streams if (inplace and streams.is_contiguous()) else torch.empty_like(streams, memory_format=torch.contiguous_format)
        out1 = torch.empty((t, h), dtype=next_norm1.dtype, device=streams.device)
        has2 = next_read2 is not None and next_norm2 is not None
        out2 = torch.empty((t, h), dtype=next_norm2.dtype, device=streams.device) if has2 else out1
        if t == 0:
            return new_streams, ((out1, out2) if has2 else out1)
        has_extra = extra_update is not None
        if (streams.is_cuda and streams.dtype == torch.bfloat16 and update.dtype == torch.bfloat16
                and h == 3072 and self.read_logit.shape[0] == 3 and next_norm1.dtype == torch.bfloat16):
            from hibana.kernels import nemochonk_ops
            nemochonk_ops.wide_write_read_rms(
                streams, update, extra_update if has_extra else update,
                self.write_logit, self.retention_logit, new_streams,
                next_read1, next_norm1, out1,
                next_read2 if has2 else next_read1, next_norm2 if has2 else next_norm1, out2,
                eps, self.max_forget, True, has_extra, has2,
            )
            return new_streams, ((out1, out2) if has2 else out1)
        block = triton.next_power_of_2(h)
        _wide_write_read_rms_kernel[(t,)](
            streams, update, extra_update if has_extra else update,
            self.write_logit, self.retention_logit, new_streams,
            next_read1, next_norm1, out1,
            next_read2 if has2 else next_read1, next_norm2 if has2 else next_norm1, out2,
            streams.stride(0), update.stride(0), extra_update.stride(0) if has_extra else 0,
            out1.stride(0), out2.stride(0) if has2 else 0,
            eps, self.max_forget,
            NUM_STREAMS=self.read_logit.shape[0], HIDDEN_SIZE=h, BLOCK_SIZE=block,
            DO_WRITE=True, HAS_EXTRA=has_extra, HAS_READ2=has2,
            num_warps=4,
        )
        return new_streams, ((out1, out2) if has2 else out1)
