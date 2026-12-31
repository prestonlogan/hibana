"""Small BF16 attention matrices on each of the four GB10 tensor-parallel ranks."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _project(
    X,
    WEIGHT,
    OUT,
    M,
    H: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    XR: tl.constexpr,
    XH: tl.constexpr,
    WH: tl.constexpr,
    WN: tl.constexpr,
    WK: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """One program owns a set of output channels for a single head, in input K order."""
    pid = tl.program_id(0)
    head = pid // (N // BN)
    col = (pid % (N // BN)) * BN + tl.arange(0, BN)
    lane = tl.arange(0, 16)
    # Tensor cores take a 16-column tile. Feed inactive lanes an existing
    # row and mask the stores. This keeps padding out of the KV stream.
    row = tl.minimum(lane % 8, M - 1)
    k = tl.arange(0, BK)
    acc = tl.full((BN, 16), 0.0, tl.float32)
    for t in range(K // BK):
        d = t * BK + k
        x = tl.load(X + head * XH + row[:, None] * XR + d[None, :])
        w = tl.load(WEIGHT + head * WH + col[:, None] * WN + d[None, :] * WK)
        acc = tl.dot(w, tl.trans(x), acc)
    dst = OUT + head * N + col[:, None] + lane[None, :] * H * N
    tl.store(dst, acc, lane[None, :] < M)


def project(x, weight, *, fp32=False):
    """Handle Q-B, absorbed key, expanded value and O. Write flattened token-major output."""
    m = len(x)
    h = 1 if weight.ndim == 2 else weight.shape[0]
    n, k = weight.shape[-2:]
    if (
        not 1 <= m <= 8
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.device != weight.device
        or x.ndim != weight.ndim
        or x.ndim not in (2, 3)
        or (h == 1) != (x.ndim == 2)
        or not x.is_cuda
        or x.stride(-1) != 1
        or x.shape[-1] != k
        or (h != 1 and x.shape[1] != h)
    ):
        raise ValueError("Invalid TP4 attention projection")
    if (h, n, k) == (1, 4096, 2048):
        bn, bk, warps, stages = 32, 256, 2, 4
    elif (h, n, k) == (16, 512, 192):
        bn, bk, warps, stages = 32, 32, 1, 2
    elif (h, n, k) == (16, 256, 512):
        bn, bk, warps, stages = 16, 256, 1, 4
    elif (h, n, k) == (1, 6144, 4096):
        bn, bk, warps, stages = 16, 256, 1, 6
    else:
        raise ValueError("Unsupported projection shape")
    out = torch.empty((m, h * n), device=x.device, dtype=torch.float32 if fp32 else x.dtype)
    _project[(h * (n // bn),)](
        x,
        weight,
        out,
        m,
        h,
        k,
        n,
        x.stride(0),
        x.stride(1) if h > 1 else 0,
        weight.stride(0) if h > 1 else 0,
        weight.stride(-2),
        weight.stride(-1),
        bn,
        bk,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def query(q_norm, wqb, wkc):
    q = project(q_norm, wqb).view(-1, 16, 256)
    base, rotary = q.split((192, 64), dim=-1)
    absorbed = project(base, wkc.transpose(1, 2))
    return absorbed.view(-1, 16, 512), rotary


def output(context, wvc, wo):
    # Write the 16 head results directly in the order expected by O.
    flat = project(context, wvc)
    return project(flat, wo, fp32=True)
