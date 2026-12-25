"""Write absorbed TP4 queries directly into the 576-channel attention input."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotary(ROTARY, COS, SIN, OUT, HEADS: tl.constexpr, GROUP: tl.constexpr):
    head = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    freq = tl.arange(0, 32)
    src = ROTARY + head[:, None] * 256 + freq[None, :] * 2
    a = tl.load(src).to(tl.float32)
    b = tl.load(src + 1).to(tl.float32)
    token = head // HEADS
    angle = token[:, None] * 32 + freq[None, :]
    c = tl.load(COS + angle)
    s = tl.load(SIN + angle)
    dst = OUT + head[:, None] * 576 + 512 + freq[None, :] * 2
    tl.store(dst, a * c - b * s)
    tl.store(dst + 1, b * c + a * s)


def write_rotary(q, cos, sin, out):
    _rotary[(len(q),)](q[:, :, 192:], cos, sin, out, 16, 16, num_warps=4, enable_fp_fusion=False)


def direct(q, wkc, cos, sin):
    """q is the contiguous 16-head Q-B projection. Only for full prefill tiles."""
    if (
        q.shape != (512, 16, 256)
        or q.dtype != torch.bfloat16
        or not q.is_cuda
        or not q.is_contiguous()
        or wkc.shape != (16, 192, 512)
        or cos.shape != (512, 1, 32)
        or sin.shape != cos.shape
        or not (cos.is_contiguous() and sin.is_contiguous())
        or cos.dtype != torch.float32
        or sin.dtype != cos.dtype
        or not (q.device == wkc.device == cos.device == sin.device)
    ):
        raise ValueError("Invalid TP4 query tile")
    out = q.new_empty(512, 16, 576)
    # Interleave the heads at the GEMM destination. Each batch writes
    # disjoint 512-column rows and leaves the last 64 channels free.
    torch.bmm(q[:, :, :192].transpose(0, 1), wkc, out=out[:, :, :512].transpose(0, 1))
    write_rotary(q, cos, sin, out)
    return out
