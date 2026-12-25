"""GB10 layer normalization and MLA query packing for BF16 activations."""

import torch
import triton
import triton.language as tl


def rms(x, weight):
    """Use PyTorch's vectorized CUDA reduction, keeping the reference addition order.

    The BF16 specialization accumulates and applies the weights in float32.
    Explicit eps is required because the default depends on input dtype.
    """
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("Fused GLM RMSNorm expects BF16 inputs and weights")
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, 1.0e-5)


@triton.jit
def _pack(
    BASE,
    ROTARY,
    COS,
    SIN,
    OUT,
    HEADS: tl.constexpr,
    STRIDE_B: tl.constexpr,
    STRIDE_BH: tl.constexpr,
    STRIDE_R: tl.constexpr,
    STRIDE_RH: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // HEADS
    head = row % HEADS
    c = tl.arange(0, 512)
    v = tl.load(BASE + token * STRIDE_B + head * STRIDE_BH + c)
    tl.store(OUT + row * 576 + c, v)
    i = tl.arange(0, 32)
    tail = ROTARY + token * STRIDE_R + head * STRIDE_RH + i * 2
    a = tl.load(tail).to(tl.float32)
    b = tl.load(tail + 1).to(tl.float32)
    cos = tl.load(COS + token * 32 + i)
    sin = tl.load(SIN + token * 32 + i)
    ptr = OUT + row * 576 + 512 + i * 2
    tl.store(ptr, a * cos - b * sin)
    tl.store(ptr + 1, b * cos + a * sin)


def pack(base, rotary, cos, sin):
    """Materialize the 512 latent and 64 interleaved rotary channels in one pass."""
    rows, heads, width = base.shape
    if (
        width != 512
        or rotary.shape != (rows, heads, 64)
        or base.stride(-1) != 1
        or rotary.stride(-1) != 1
        or not (cos.is_contiguous() and sin.is_contiguous())
    ):
        raise ValueError("Bad MLA layout for fused pack")
    out = torch.empty((rows, heads, 576), dtype=base.dtype, device=base.device)
    # Match the reference's separate fp32 rounding for each product.
    _pack[(rows * heads,)](
        base,
        rotary,
        cos,
        sin,
        out,
        heads,
        base.stride(0),
        base.stride(1),
        rotary.stride(0),
        rotary.stride(1),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out
