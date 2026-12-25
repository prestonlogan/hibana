"""One exact 512-row TP4 dense or shared MLP on GB10."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hibana.v1.models.glm54.target.kernels.shared_mlp import _silu_product


@triton.jit
def _activate(PAIR, HIDDEN, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = i // N * (2 * N) + i % N
    gate = tl.load(PAIR + p)
    up = tl.load(PAIR + p + N)
    tl.store(HIDDEN + i, _silu_product(gate, up))


@triton.jit
def _down(HIDDEN, WEIGHT, ROUTED, OUT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    m = pid % (512 // BM) * BM + tl.arange(0, BM)
    n = pid // (512 // BM) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(512 // BK):
        k = j * BK + tl.arange(0, BK)
        x = tl.load(HIDDEN + m[:, None] * 512 + k[None, :])
        w = tl.load(WEIGHT + n[:, None] * 512 + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    # F.linear rounds before PyTorch adds the routed contribution.
    idx = m[:, None] * 6144 + n[None, :]
    y = acc.to(tl.bfloat16)
    tl.store(OUT + idx, y + tl.load(ROUTED + idx))


def pack(gate, up, down):
    """Keep the original narrow kernels' two contiguous matrix views."""
    if (
        gate.shape not in ((512, 6144), (3072, 6144))
        or up.shape != gate.shape
        or down.shape != (6144, len(gate))
        or any(
            t.device != gate.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
            for t in (gate, up, down)
        )
    ):
        raise ValueError("Unexpected TP4 gate or up projection shape")
    pair = torch.cat((gate, up))
    return pair, *pair.chunk(2)


def activate(projected):
    if (
        not projected.is_cuda
        or projected.dtype != torch.bfloat16
        or projected.shape not in ((512, 1024), (512, 6144))
        or not projected.is_contiguous()
    ):
        raise ValueError("Expected one packed 512-row gate and up projection")
    n = projected.size(1) // 2
    hidden = projected.new_empty((512, n))
    _activate[(512 * n // 1024,)](projected, hidden, n, 1024, num_warps=4, enable_fp_fusion=False)
    return hidden


def forward(x, pair, down, routed):
    """Preserve the BF16 gate, up, SiLU, product and down rounding points."""
    hidden = activate(F.linear(x, pair))
    if routed is None:
        return F.linear(hidden, down)
    if (
        hidden.shape != (512, 512)
        or down.shape != (6144, 512)
        or routed.shape != (512, 6144)
        or any(
            t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (down, routed)
        )
    ):
        raise ValueError("Expected one full TP4 shared expert tile and matching routed output")
    out = torch.empty_like(routed)
    bm, bn, bk = 128, 128, 32
    _down[(512 // bm * (6144 // bn),)](hidden, down, routed, out, bm, bn, bk, num_warps=4, num_stages=3)
    return out
