"""The device accept's per-round device inputs in one launch (HIBANA_ACCEPT_PACKED).

The drafts y [b, k], their law q [b, k, W] and its candidates [b, k, W] are three strided device copies into the accept
graph's static buffers; this kernel does all three (the same values, bit for bit: plain loads and stores)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _copy3(Y, Q, S, YD, QD, SD, N1, N2, K, W,
           Y0, Y1, Q0, Q1, Q2, S0, S1, S2, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m1 = i < N1
    row, col = i // K, i % K
    tl.store(YD + i, tl.load(Y + row * Y0 + col * Y1, m1, 0), m1)
    m2 = i < N2
    w, rc = i % W, i // W
    r2, c2 = rc // K, rc % K
    tl.store(QD + i, tl.load(Q + r2 * Q0 + c2 * Q1 + w * Q2, m2, 0.0), m2)
    tl.store(SD + i, tl.load(S + r2 * S0 + c2 * S1 + w * S2, m2, 0), m2)


def supported(y, q, support, y_dst, q_dst, s_dst, k) -> bool:
    b = y.shape[0]
    return (y.is_cuda and y.dtype == y_dst.dtype == torch.int64 and q.dtype == q_dst.dtype == torch.float32
            and support.dtype == s_dst.dtype == torch.int64 and y.shape[1] >= k and q.shape[:2] == support.shape[:2]
            and q.shape[1] >= k and q.shape[0] == support.shape[0] == b and q.shape[2] == support.shape[2] == q_dst.shape[2]
            and y_dst.shape == (b, k) and q_dst.shape == s_dst.shape == (b, k, q.shape[2])
            and y_dst.is_contiguous() and q_dst.is_contiguous() and s_dst.is_contiguous())


def copy3(y, q, support, y_dst, q_dst, s_dst, k) -> None:
    """y_dst[:] = y[:, :k]; q_dst[:] = q[:, :k]; s_dst[:] = support[:, :k] in one launch (y_dst etc. hold b rows)."""
    b, w = y_dst.shape[0], q.shape[2]
    n1, n2 = b * k, b * k * w
    grid = (triton.cdiv(max(n1, n2), 512),)
    _copy3[grid](y, q, support, y_dst, q_dst, s_dst, n1, n2, k, w,
                 y.stride(0), y.stride(1), q.stride(0), q.stride(1), q.stride(2),
                 support.stride(0), support.stride(1), support.stride(2), 512)


def reference(y, q, support, y_dst, q_dst, s_dst, k) -> None:
    b = y_dst.shape[0]
    y_dst.copy_(y[:b, :k])
    q_dst.copy_(q[:b, :k])
    s_dst.copy_(support[:b, :k])
