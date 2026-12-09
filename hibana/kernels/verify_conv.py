"""Verification convolution: BF16 products, FP32 accumulation and SiLU."""
import torch
import triton
import triton.language as tl


@triton.jit
def _convolve(X, State, Weight, Slots, Windows, Out, RowSeq, RowPos,
              N: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
              C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
              W0: tl.constexpr, W1: tl.constexpr,
              O0: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr, O3: tl.constexpr,
              SILU: tl.constexpr, RAGGED: tl.constexpr, BLOCK: tl.constexpr, LEAVES: tl.constexpr = 0,
              LEAVES2: tl.constexpr = 0):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    channel = i % D
    if RAGGED:  # packed sequences of their own lengths: each row's sequence and position within it
        row = i // D
        batch = tl.load(RowSeq + row, valid, 0)
        token = tl.load(RowPos + row, valid, 0)
    else:
        token, batch = i // D % S, i // (D * S)
    slot = tl.load(Slots + batch, valid, 0)
    acc = tl.full((BLOCK,), 0, tl.float32)
    if (LEAVES > 0) or (LEAVES2 > 0):
        # pos-1 leaves read as row 1, pos-2 leaves as row 2; both read themselves at the current tap
        t_main = S - LEAVES - LEAVES2
        is_l1 = (token >= t_main) & (token < t_main + LEAVES)
        is_l2 = token >= t_main + LEAVES
        position = tl.where(is_l1, 1, tl.where(is_l2, 2, token))
    else:
        position = token
    for tap in tl.static_range(4):
        index = position + tap - 3
        if ((LEAVES > 0) or (LEAVES2 > 0)) and tap == 3:
            xrow = token  # a leaf reads itself, not row 1
        else:
            xrow = index
        history = tl.load(State + slot * C0 + channel * C1 + (index + 3) * C2,
                          valid & (index < 0), 0)
        if RAGGED:  # a sequence's rows are contiguous: position index is `tap - 3` rows back
            current = tl.load(X + (row + tap - 3) * D + channel, valid & (index >= 0), 0)
        else:
            current = tl.load(X + (batch * S + xrow) * D + channel,
                              valid & (index >= 0), 0)
        value = tl.where(index < 0, history, current)
        weight = tl.load(Weight + channel * W0 + tap * W1, valid, 0).to(tl.float32)
        product = (value.to(tl.float32) * weight).to(tl.bfloat16).to(tl.float32)
        if tap == 0:
            acc = product
        else:
            # The shared convolution kernel rounds products to BF16 but
            # accumulates them in FP32. Rounding each partial sum changes the
            # target during verification, despite matching prefill outputs.
            acc = acc + product
        if tap > 0:
            tl.store(Windows + batch * O0 + token * O1 + channel * O2 + (tap - 1) * O3,
                     value, valid)
    if SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(Out + i, acc, valid)


def verify_convolve(x, state, weight, slots, windows, steps, *, activation=True, rows_seq=None, rows_pos=None, leaves=0, leaves2=0):
    """Return convolution/SiLU and write each candidate's three-token state.

    The committed state is read-only. Window strides may retain a larger
    verification capacity than this call's width; unused rows stay untouched.
    With `rows_seq` and `rows_pos` (int32 [rows]: each row's sequence and position in it, a sequence's rows
    contiguous and in order) the sequences have their own lengths, at most `steps`.
    With `leaves` L1 > 0 the first L1 trailing rows are alternatives to row 1 (children of row 0); the next L2 are
    alternatives to row 2 (children of rows 0 and 1). Each reads as its position and itself at the current tap; its
    window lands in its own row.
    """
    if x.ndim != 2 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError('verification convolution requires a contiguous BF16 matrix')
    rows, dim = x.shape
    ragged = rows_seq is not None
    if leaves and (ragged or steps < leaves + leaves2 + 2):
        raise ValueError('verification leaves need fixed-length sequences with a main chain of at least two rows')
    if leaves2 and (ragged or steps < leaves + leaves2 + 3):
        raise ValueError('position-two verification leaves need a main chain of at least three rows')
    if ragged:  # each row names its sequence
        layout_ok = (rows_pos is not None and rows_seq.shape == rows_pos.shape == (rows,)
                     and rows_seq.dtype == rows_pos.dtype == torch.int32)
    else:  # `steps` rows a sequence
        layout_ok = steps >= 1 and rows % steps == 0 and slots.shape == (rows // steps,)
    if (not layout_ok or not slots.is_contiguous() or state.shape[1:] != (dim, 3) or weight.shape != (dim, 4)
            or windows.shape[0] < slots.shape[0] or windows.shape[1] < steps or windows.shape[2:] != (dim, 3)
            or any(t.dtype != x.dtype for t in (state, weight, windows))):
        raise ValueError('invalid verification convolution or state geometry')
    out = torch.empty_like(x)
    _convolve[(triton.cdiv(x.numel(), 512),)](
        x, state, weight, slots, windows, out, rows_seq if ragged else slots, rows_pos if ragged else slots,
        x.numel(), dim, steps, *state.stride(), *weight.stride(), *windows.stride(), activation, ragged, 512,
        int(leaves), int(leaves2), enable_fp_fusion=False)
    return out
