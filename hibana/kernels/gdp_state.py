"""Triton helpers for writing the GDP FP16 state pool."""

import triton
import triton.language as tl


@triton.jit
def _gdp_state_fp16_sr(h, element, slot, layer):
    bits = h.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7fffffff
    r, _, _, _ = tl.philox(0x5348415241520001, element.to(tl.uint32),
                           tl.cast(slot, tl.uint32), tl.cast(layer, tl.uint32), bits, 5)
    rounded = ((bits + (r & 0x1fff)) & 0xffffe000).to(tl.float32, bitcast=True)
    normal = (magnitude >= 0x38800000) & (magnitude < 0x477fe000)
    return tl.where(normal, rounded, h).to(tl.float16)


@triton.jit
def _store_gdp_state(ptr, h, element, slot, layer, mask):
    if ptr.dtype.element_ty == tl.float16:
        h = _gdp_state_fp16_sr(h, element, slot, layer)
    tl.store(ptr, h, mask=mask)


@triton.jit
def _copy_gdp_state_fp16_sr(dst, src, layer, slot, N: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(src + x, x < N, 0).to(tl.float32)
    _store_gdp_state(dst + x, h, x, slot, layer, x < N)


def copy_state_fp16_sr(dst, src, layer, slot):
    """Store an exported chunk snapshot in its committed FP16 format."""
    n = dst.numel()
    _copy_gdp_state_fp16_sr[(triton.cdiv(n, 256),)](dst, src, layer, slot, n, 256)
