"""Native GB10 kernels for NemoChonk Gated Delta Product (GDP, num_householder=3).

Provides:
- K2: `gdp_decode_prep` — fused causal conv1d (k=4, SiLU) + w_decay_beta GEMV for decode/verify;
  `causal_conv1d_rowmajor_split` — the prefill conv over row-major rows, split into q | k | v
- K3: `gdp_decode`, `gdp_verify`, `gdp_commit`, and `AcceptedState` (bit-exact verify->commit replay)
- K5: `rms_norm_gated` — grouped RMSNormGated (group_size=64, norm_before_gate=False, SiLU)
"""
from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

_SRC = Path(__file__).resolve().parent / "csrc" / "gdp.cu"
_CONV_SRC = Path(__file__).resolve().parent / "csrc" / "gdp_conv1d.cu"


def _as_i32(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.int32 and t.is_contiguous() else t.to(torch.int32).contiguous()


@functools.cache
def _module():
    return load_cuda_extension("hibana_gdp", _SRC)


@functools.cache
def _conv_module():
    return load_cuda_extension("hibana_gdp_conv1d", _CONV_SRC)


def causal_conv1d_rowmajor_split(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_lens_cpu: tuple[int, ...] | list[int] | None = None,
    conv_state_indices: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int | None = -1,
    q_dim: int = 0,
    k_dim: int = 0,
    v_dim: int = 0,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    conv_out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-major fused width-4 causal conv1d + optional SiLU + optional Q/K/V split.

    Operates directly on row-major BF16 ``x [T, D]`` (``stride(-1) == 1``, arbitrary
    ``stride(0)``) without transposing, reading/updating ``conv_states [slots, D, >=3]``
    in place, and writing directly into contiguous ``(q_out, k_out, v_out)`` or
    ``conv_out [T, D]``.
    """
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"unsupported activation {activation!r}")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.stride(-1) != 1:
        raise ValueError(f"x must be [T, D] BF16 with stride(-1)==1, got {x.shape}, {x.dtype}, {x.stride()}")
    t_total, dim = x.shape
    if weight.shape != (dim, 4):
        raise ValueError(f"weight must have shape ({dim}, 4), got {tuple(weight.shape)}")

    slot_indices = conv_state_indices if conv_state_indices is not None else cache_indices
    if slot_indices is not None and (slot_indices.dtype != torch.int32 or not slot_indices.is_contiguous()):
        slot_indices = slot_indices.to(torch.int32).contiguous()
    cu = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.to(torch.int32).contiguous()
    init = (
        has_initial_state.contiguous()
        if (has_initial_state is not None and not has_initial_state.is_contiguous())
        else has_initial_state
    )

    has_split_tensors = (q_out is not None) or (k_out is not None) or (v_out is not None)
    split_mode = has_split_tensors or (q_dim > 0) or (k_dim > 0)
    if split_mode:
        if has_split_tensors:
            if q_out is None or k_out is None or v_out is None:
                raise ValueError("q_out, k_out, and v_out must all be provided together")
            q_d = q_dim if q_dim > 0 else q_out.shape[1]
            k_d = k_dim if k_dim > 0 else k_out.shape[1]
            v_d = v_dim if v_dim > 0 else v_out.shape[1]
        else:
            q_d = q_dim
            k_d = k_dim
            v_d = v_dim if v_dim > 0 else (dim - q_d - k_d)
            q_out = torch.empty((t_total, q_d), dtype=x.dtype, device=x.device)
            k_out = torch.empty((t_total, k_d), dtype=x.dtype, device=x.device)
            v_out = torch.empty((t_total, v_d), dtype=x.dtype, device=x.device)
        if q_d <= 0 or k_d <= 0 or v_d <= 0 or (q_d + k_d + v_d != dim):
            raise ValueError(f"invalid split dims ({q_d}, {k_d}, {v_d}) for D={dim}")
        if t_total == 0:
            return q_out, k_out, v_out
    else:
        q_d = k_d = v_d = 0
        if conv_out is None:
            conv_out = torch.empty((t_total, dim), dtype=x.dtype, device=x.device)
        if t_total == 0:
            return conv_out

    if seq_lens_cpu:
        max_seqlen_hint = max(seq_lens_cpu)
        total_chunks_hint = sum((s + 127) // 128 for s in seq_lens_cpu if s > 0)
    else:
        max_seqlen_hint = t_total
        total_chunks_hint = 0

    _conv_module().causal_conv1d_rowmajor_split(
        x,
        weight,
        conv_states,
        cu,
        slot_indices,
        init,
        q_out,
        k_out,
        v_out,
        conv_out,
        q_d,
        k_d,
        v_d,
        activation in ("silu", "swish"),
        -1 if pad_slot_id is None else int(pad_slot_id),
        pad_slot_id is not None,
        int(max_seqlen_hint),
        int(total_chunks_hint),
    )
    return (q_out, k_out, v_out) if split_mode else conv_out


def gdp_decode_prep(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    slots: torch.Tensor,
    hidden: torch.Tensor | None = None,
    w_decay_beta: torch.Tensor | None = None,
    *,
    num_heads: int = 24,
    num_householder: int = 3,
    conv_windows: torch.Tensor | None = None,
    steps: int = 1,
    inplace_conv: bool = False,
    db_in: torch.Tensor | None = None,
    compact_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused width-4 SiLU causal conv1d update + `hidden @ w_decay_beta.T` (or precomputed `db_in`) for decode & verify.

    Returns `(qkv_conv, decay, beta_logits)`:
    - `qkv_conv`: `[T, conv_dim]` BF16
    - `decay`: `[T, num_heads]` BF16
    - `beta_logits`: `[T, num_heads, num_householder]` BF16
    """
    qkv_conv, db = _module().gdp_decode_prep(
        x,
        conv_state,
        conv_weight,
        _as_i32(slots),
        hidden,
        w_decay_beta,
        conv_windows,
        steps,
        inplace_conv,
        db_in,
        compact_raw,
    )
    t = qkv_conv.shape[0]
    decay = db[:, :num_heads]
    beta_logits = db[:, num_heads:].view(t, num_heads, num_householder)
    return qkv_conv, decay, beta_logits


def gdp_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """In-place U=3 Householder GDP decode over FP32 `state [slots, HV, 64, 128]`.

    `q`: `[T, H, 128]`, `k`: `[T, H, 3, 128]`, `v`: `[T, HV, 3, 64]`,
    `decay`: `[T, HV]`, `beta_logits`: `[T, HV, 3]`. Returns `[T, HV, 64]` BF16.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _module().gdp_recurrence(
        q, k, v, decay, beta_logits, A_log, dt_bias, float(scale),
        state, _as_i32(state_indices), True,
        None, None, None, None, None, None, None,
    )


def gdp_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    *,
    scale: float | None = None,
    intermediate_states_buffer: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    cache_ring: bool = False,
    replayssm_rawk: torch.Tensor | None = None,
    replayssm_rawv: torch.Tensor | None = None,
    replayssm_g: torch.Tensor | None = None,
    replayssm_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Speculative verify U=3 GDP recurrence (leaves `initial_state_source` untouched).

    Records raw inputs into the replay ring when `cache_ring=True` (or into `intermediate_states_buffer`)
    so `gdp_commit` replays the accepted prefix bit-for-bit. Returns `[T, HV, 64]` BF16.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    idx = _as_i32(initial_state_indices)
    inter_idx = (
        _as_i32(intermediate_state_indices)
        if (intermediate_states_buffer is not None and intermediate_state_indices is not None)
        else None
    )
    ring_idx = (
        _as_i32(intermediate_state_indices if intermediate_state_indices is not None else torch.arange(idx.numel(), dtype=torch.int32, device=q.device))
        if cache_ring
        else None
    )
    return _module().gdp_recurrence(
        q, k, v, decay, beta_logits, A_log, dt_bias, float(scale),
        initial_state_source, idx, False,
        intermediate_states_buffer,
        inter_idx,
        replayssm_rawk if cache_ring else None,
        replayssm_rawv if cache_ring else None,
        replayssm_g if cache_ring else None,
        replayssm_beta if cache_ring else None,
        ring_idx,
    )


def gdp_recurrence_w3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    o_norm_weight: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    inplace_update: bool,
    scale: float | None = None,
    eps: float = 1e-5,
    intermediate_state_indices: torch.Tensor | None = None,
    cache_ring: bool = False,
    replayssm_rawk: torch.Tensor | None = None,
    replayssm_rawv: torch.Tensor | None = None,
    replayssm_g: torch.Tensor | None = None,
    replayssm_beta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GDP decode/verify recurrence + `rms_norm_gated_w3` (`group_size=64`) -> `(q_e4m3, fp32_scale)`."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    idx = _as_i32(state_indices)
    z2 = z.reshape(-1, z.shape[-1])
    if z2.stride(-1) != 1 or z2.stride(0) % 8 != 0 or (z2.data_ptr() & 15) != 0:
        z2 = z2.contiguous()
    w = o_norm_weight if (o_norm_weight.is_contiguous() and (o_norm_weight.data_ptr() & 15) == 0) else o_norm_weight.contiguous()
    ring_idx = (
        _as_i32(intermediate_state_indices if intermediate_state_indices is not None else torch.arange(idx.numel(), dtype=torch.int32, device=q.device))
        if cache_ring
        else None
    )
    return _module().gdp_recurrence_w3(
        q, k, v, z2, w, decay, beta_logits, A_log, dt_bias, float(scale), float(eps),
        state, idx, bool(inplace_update),
        replayssm_rawk if cache_ring else None,
        replayssm_rawv if cache_ring else None,
        replayssm_g if cache_ring else None,
        replayssm_beta if cache_ring else None,
        ring_idx,
    )


def gdp_commit(
    state: torch.Tensor,
    raw_k: torch.Tensor,
    raw_v: torch.Tensor,
    gates: torch.Tensor,
    betas: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Replay the first `counts[r]` tokens of row `r` over `state[:, slots[r]]`, bit-identical to `gdp_verify`."""
    _module().gdp_commit(state, raw_k, raw_v, gates, betas, _as_i32(slots), _as_i32(counts))


class _ReplayInputs(dict):
    """Per-layer `gdp_verify` kwargs map carrying `compact_conv` metadata without polluting `**layer_inputs[lid]`."""

    def __init__(self, mapping: dict, *, compact_conv: bool = False):
        super().__init__(mapping)
        self.compact_conv = compact_conv


class AcceptedState:
    """Bounded verify replay ring for U=3 GDP, compatible with `hibana/engine/spec.py`."""

    def __init__(self, pool, batch: int, steps: int, key_heads: int, num_householder: int = 3, *, compact_conv: bool = False):
        layers, _, hv, v, k = pool.ssm_all.shape
        device = pool.ssm_all.device
        self.batch = batch
        self.steps = steps
        self.num_householder = num_householder
        self.compact_conv = bool(compact_conv) and device.type == "cuda"
        self.raw_k = torch.empty((layers, batch, key_heads, steps, num_householder, k), dtype=torch.bfloat16, device=device)
        self.raw_v = torch.empty((layers, batch, hv, steps, num_householder, v), dtype=torch.bfloat16, device=device)
        self.gates = torch.empty((layers, batch, hv, steps), dtype=torch.float32, device=device)
        self.betas = torch.empty((layers, batch, hv, steps, num_householder), dtype=torch.float32, device=device)
        self.layer_inputs = _ReplayInputs(
            {
                lid: dict(
                    cache_ring=True,
                    replayssm_rawk=self.raw_k[j],
                    replayssm_rawv=self.raw_v[j],
                    replayssm_g=self.gates[j],
                    replayssm_beta=self.betas[j],
                )
                for j, lid in enumerate(pool.layer_ids)
            },
            compact_conv=self.compact_conv,
        )

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.raw_k, self.raw_v, self.gates, self.betas))

    def run(self, pool, slots: torch.Tensor, counts: torch.Tensor) -> None:
        gdp_commit(pool.ssm_all, self.raw_k, self.raw_v, self.gates, self.betas, slots, counts)

    def commit_conv(self, pool, conv_windows_all: torch.Tensor, slots: torch.Tensor, counts: torch.Tensor) -> bool:
        """Fused graph-safe conv-window commit across all GDP layers; skips padded rows (`count == 0`)."""
        conv_all = pool.conv_all
        if not (
            conv_all.is_cuda and conv_windows_all.is_cuda and slots.is_cuda and counts.is_cuda
            and conv_windows_all.device == conv_all.device and slots.device == conv_all.device and counts.device == conv_all.device
            and conv_all.ndim == 4 and conv_windows_all.ndim == 5 and conv_all.shape[0] > 0
            and conv_all.shape[1] > 0 and conv_windows_all.shape[2] > 0
            and slots.numel() == counts.numel() and conv_windows_all.shape[1] >= slots.numel()
            and conv_all.shape[0] == conv_windows_all.shape[0] and conv_all.shape[2:] == conv_windows_all.shape[3:]
            and conv_all.dtype == conv_windows_all.dtype
        ):
            if self.compact_conv:
                raise ValueError("compact_conv commit_conv requires matching CUDA conv_all and conv_windows_all layouts")
            return False
        if slots.numel() == 0:
            return True
        if self.compact_conv:
            if not (conv_all.stride(3) == 1 and conv_all.stride(2) == 3 and conv_windows_all[0].is_contiguous() and conv_all.shape[3] == 3):
                raise ValueError(
                    f"compact_conv commit_conv requires contiguous [L, B, steps, D, 3] windows and stride-(..., 3, 1) conv_all, "
                    f"got conv_all.shape={tuple(conv_all.shape)} conv_all.stride={conv_all.stride()}"
                )
            layers, batch, steps, dim, _ = conv_windows_all.shape
            raw_x = conv_windows_all.as_strided((layers, batch, steps, dim), (conv_windows_all.stride(0), steps * dim, dim, 1))
            _module().gdp_commit_conv_raw(conv_all, raw_x, _as_i32(slots), _as_i32(counts))
            return True
        if not (conv_all[0, 0].is_contiguous() and conv_windows_all[0, 0, 0].is_contiguous()):
            return False
        from hibana.kernels.mamba2 import commit_conv as _commit_conv
        _commit_conv(conv_all, conv_windows_all, slots.contiguous(), counts.contiguous())
        return True


def rms_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Grouped RMSNormGated: `norm(x * silu(z))` per group of `group_size` channels."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    z2 = z.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if z2.stride(-1) != 1:
        z2 = z2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    return _module().rms_norm_gated(x2, z2, w, group_size, float(eps)).reshape(shape)


def rms_norm_gated_w3(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `rms_norm_gated` (`group_size=64`) + bit-exact W3 per-32 E4M3 quantization `(q, fp32_scale)`."""
    x2 = x.reshape(-1, x.shape[-1])
    z2 = z.reshape(-1, z.shape[-1])
    if x2.stride(-1) != 1 or x2.stride(0) % 8 != 0 or (x2.data_ptr() & 15) != 0:
        x2 = x2.contiguous()
    if z2.stride(-1) != 1 or z2.stride(0) % 8 != 0 or (z2.data_ptr() & 15) != 0:
        z2 = z2.contiguous()
    w = weight if (weight.is_contiguous() and (weight.data_ptr() & 15) == 0) else weight.contiguous()
    assert group_size == 64 and x2.shape[-1] % 64 == 0
    return _module().rms_norm_gated_w3(x2, z2, w, float(eps))
