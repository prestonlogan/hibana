"""b12x CuTe GDP prefill wrapper using prepared plan, exact max_live_tokens capping, and native checkpoint export.

Dispatched for prefill chunks with t >= 256 so short decode/TTFT prompts pay zero wrapper overhead.
"""

from __future__ import annotations

import logging
import torch

_CACHE: dict[tuple, dict] = {}
MIN_TOKENS = 256


def _get_prepared(device: torch.device, num_heads: int, num_h: int, max_tokens: int, max_seqs: int, num_slots: int) -> dict:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cap_t = max(4096, ((max_tokens + 4095) // 4096) * 4096)
    cap_s = max(16, max_seqs)
    key = (dev_idx, num_heads, num_h, cap_t, cap_s, num_slots)
    entry = _CACHE.get(key)
    if entry is not None:
        return entry

    import cutlass, cutlass.utils
    if not hasattr(cutlass, "memory"):
        cutlass.memory = cutlass.utils
    import b12x.sequence.gdp_prefill as b_gdp
    from b12x.preparation.session import _prepare_default

    log = logging.getLogger("b12x.preparation")
    prev = log.level
    log.setLevel(logging.ERROR)
    try:
        caps = b_gdp.Caps(
            device=device,
            max_tokens=cap_t,
            max_seqs=cap_s,
            max_state_slots=num_slots,
            heads=num_heads,
            num_householder=num_h,
            qk_l2norm=True,
            fused_gate=True,
            checkpoint_export=True,
            null_state_index=-1,
        )
        p = b_gdp.plan(caps, override=None)
        _prepare_default(p)
    finally:
        log.setLevel(prev)

    spec = p.scratch_specs()[0]
    scratch = torch.empty(spec.nbytes, dtype=torch.uint8, device=device)

    entry = {
        "plan": p,
        "scratch": scratch,
        "b_gdp": b_gdp,
        "cap_s": cap_s,
    }
    _CACHE[key] = entry
    return entry


def gdp_prefill_with_plan(
    q: torch.Tensor,          # [T, H, K] bf16 contiguous
    k: torch.Tensor,          # [T, H, P, K] bf16 contiguous
    v: torch.Tensor,          # [T, H, P, V] bf16 contiguous
    decay: torch.Tensor,      # [T, H] bf16
    beta: torch.Tensor,       # [T, H, P] bf16
    A_log: torch.Tensor,      # [H] fp32
    dt_bias: torch.Tensor,    # [H] fp32
    ssm_state: torch.Tensor,  # [num_slots, H, V, K] fp32 (in-place updated)
    plan,                     # GdnPrefillPlan with pre-uploaded b12x_* device buffers
) -> torch.Tensor:
    t, num_heads, _ = q.shape
    num_h = k.shape[2]
    dv = v.shape[3]
    num_seqs = len(plan.seq_lens)
    num_slots = int(ssm_state.shape[0])

    ent = _get_prepared(q.device, num_heads, num_h, t, num_seqs, num_slots)
    b_gdp = ent["b_gdp"]

    out = torch.empty((t, num_heads, dv), dtype=torch.bfloat16, device=q.device)
    bd = b_gdp.bind(
        ent["plan"],
        scratch=ent["scratch"],
        q=q if q.is_contiguous() else q.contiguous(),
        k=k if k.is_contiguous() else k.contiguous(),
        v=v if v.is_contiguous() else v.contiguous(),
        a=decay if decay.is_contiguous() else decay.contiguous(),
        b=beta if beta.is_contiguous() else beta.contiguous(),
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=ssm_state,
        cu_seqlens=plan.b12x_cu,
        initial_state_indices=plan.b12x_init,
        final_state_indices=plan.b12x_fin,
        checkpoint_state_indices=plan.b12x_cp_idx,
        checkpoint_offsets=plan.b12x_cp_off,
        num_seqs=plan.b12x_ns,
        num_tokens=plan.b12x_nt,
        output=out,
    )
    b_gdp.run(bd, max_live_tokens=t, max_live_seqs=num_seqs)
    return out
