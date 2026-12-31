"""b12x CuTe GDP prefill wrapper using prepared plan, exact max_live_tokens capping, and native checkpoint export.

Dispatched for prefill chunks with t >= 256 so short decode/TTFT prompts pay zero wrapper overhead.
"""

from __future__ import annotations

import logging
import torch
import triton
import triton.language as tl

from hibana.kernels.gdp_state import _store_gdp_state

_CACHE: dict[tuple, dict] = {}
MIN_TOKENS = 256
MIN_SEQS = 16  # a plan covers at least this many sequences


def _get_prepared(device: torch.device, num_heads: int, num_h: int, max_tokens: int, max_seqs: int, num_slots: int) -> dict:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cap_t = max(4096, ((max_tokens + 4095) // 4096) * 4096)
    cap_s = max(MIN_SEQS, max_seqs)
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


@triton.jit
def _stage_state(pool, work, init, final, checkpoint, layer,
                 N: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr, WRITE: tl.constexpr):
    row = tl.program_id(1)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if WRITE:
        if row < B:
            slot = tl.load(final + row).to(tl.int64)
        else:
            slot = tl.load(checkpoint + row - B).to(tl.int64)
        if slot >= 0:
            h = tl.load(work + row * N + x, x < N, 0)
            _store_gdp_state(pool + slot * N + x, h, x, slot, layer, x < N)
    else:
        slot = tl.load(init + row).to(tl.int64)
        if slot >= 0:
            h = tl.load(pool + slot * N + x, x < N, 0).to(tl.float32)
            tl.store(work + row * N + x, h, x < N)


def _compact_slots(plan, num_seqs):
    rows = torch.arange(plan.b12x_init.numel(), device=plan.b12x_init.device, dtype=torch.int32)
    return (torch.where(plan.b12x_init >= 0, rows, -1),
            torch.where(plan.b12x_fin >= 0, rows, -1),
            torch.where(plan.b12x_cp_idx >= 0, rows + num_seqs, -1))


def gdp_prefill_with_plan(
    q: torch.Tensor,          # [T, H, K] bf16 contiguous
    k: torch.Tensor,          # [T, H, P, K] bf16 contiguous
    v: torch.Tensor,          # [T, H, P, V] bf16 contiguous
    decay: torch.Tensor,      # [T, H] bf16
    beta: torch.Tensor,       # [T, H, P] bf16
    A_log: torch.Tensor,      # [H] fp32
    dt_bias: torch.Tensor,    # [H] fp32
    ssm_state: torch.Tensor,  # [num_slots, H, V, K] FP32 or FP16-SR (in-place updated)
    plan,                     # GdnPrefillPlan with pre-uploaded b12x_* device buffers
    *, layer: int = 0,
) -> torch.Tensor:
    t, num_heads, _ = q.shape
    num_h = k.shape[2]
    dv = v.shape[3]
    num_seqs = len(plan.seq_lens)
    init, final, checkpoint = plan.b12x_init, plan.b12x_fin, plan.b12x_cp_idx
    work = ssm_state
    fp16 = ssm_state.dtype == torch.float16
    if fp16:
        # b12x uses a single FP32 buffer for prefix, final and checkpoint slots.
        # Stage only live rows so the scratch cost is independent of pool capacity.
        # Its row count belongs to the plan, and a plan can only be made on the thread that made the
        # first one, so every batch up to MIN_SEQS uses the same size as the warm-up.
        work = torch.empty((2 * max(MIN_SEQS, num_seqs), *ssm_state.shape[1:]), device=q.device, dtype=torch.float32)
        n = work[0].numel()
        _stage_state[(triton.cdiv(n, 256), num_seqs)](
            ssm_state, work, init, final, checkpoint, layer, n, num_seqs, 256, False)
        init, final, checkpoint = _compact_slots(plan, num_seqs)
    num_slots = work.shape[0]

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
        recurrent_state=work,
        cu_seqlens=plan.b12x_cu,
        initial_state_indices=init,
        final_state_indices=final,
        checkpoint_state_indices=checkpoint,
        checkpoint_offsets=plan.b12x_cp_off,
        num_seqs=plan.b12x_ns,
        num_tokens=plan.b12x_nt,
        output=out,
    )
    b_gdp.run(bd, max_live_tokens=t, max_live_seqs=num_seqs)
    if fp16:
        _stage_state[(triton.cdiv(n, 256), 2 * num_seqs)](
            ssm_state, work, plan.b12x_init, plan.b12x_fin, plan.b12x_cp_idx, layer, n, num_seqs, 256, True)
    return out
