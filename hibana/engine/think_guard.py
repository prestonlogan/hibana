"""Thinking budget, progressive soft-landing </think> bias, and code-aware repetition guard (THINK_GUARD v3.1).

Adds on top of THINK_GUARD v3:
  1. Progressive soft-landing </think> logit nudge (`think_close_bias(r)`):
     - Disabled when HIBANA_THINK_SOFT_BIAS <= 0 (default 0.0).
     - Completely 0.0 while think_tokens < T_start (default min(4096, 0.30 * max_new_tokens)),
       so short/normal reasoning, math/code/tool tasks, and 200-prompt Reference KL are 100% untouched.
     - Between T_start and T_end (default min(10240, 0.60 * max_new_tokens)), ramps linearly from
       0.0 to +HIBANA_THINK_SOFT_BIAS on </think> (248069). Mid-sentence logit(</think>) is -18 to -25
       so it never cuts mid-thought; at natural paragraph transitions it gently encourages the model to
       close <think> and act/answer cleanly rather than over-planning to 24.6K tokens.
  2. Clean newline-aligned hard budget close + post-close empty-EOS rescue:
     - Hard budget cap remains as the last line of defense (0.75 * max_tokens, capped at 24576).
     - When budget hits, waits up to 48 tokens for a newline/sentence boundary (198/271/13) so </think>
       is not slammed mid-word; if the model emits EOS within 8 tokens of a forced </think> with zero
       visible content or tool call, replaces EOS once with `\n\n` (271) so it produces its answer/action.
  3. Code/tool-call aware visible repetition guard (Issue 1 fix):
     - Tracks <tool_call> (248058) ... </tool_call> (248059) and ``` fences (71093, 52451).
     - Never rewrites a speculative round containing any part of a tool call.
     - Still catches real degenerate loops in thinking, visible prose, and stuck code loops.
"""
from __future__ import annotations

import collections
import sys

from hibana.engine.config import current

_BOUNDARY_IDS = frozenset((198, 271, 13))
_NL2_ID = 271


class _PhaseWindow:
    __slots__ = ("buf", "pos", "long_occ", "short_occ", "code_occ")

    def __init__(self) -> None:
        self.buf: list[int] = []
        self.pos: int = 0
        self.long_occ: dict[tuple[int, ...], collections.deque[int]] = {}
        self.short_occ: dict[tuple[int, ...], collections.deque[int]] = {}
        self.code_occ: dict[tuple[int, ...], collections.deque[int]] = {}

    def _novelty_ratio(self, tail_len: int = 256) -> float:
        tail = self.buf[-tail_len:]
        n = len(tail)
        if n < 64:
            return 1.0
        total = n - 7
        uniq = len({tuple(tail[i : i + 8]) for i in range(total)})
        return uniq / total

    def _tail_periodic(self, min_reps: int = 6, min_p1_reps: int = 32, min_span_tokens: int = 0) -> int:
        max_need = max(min_p1_reps, min_span_tokens, 64 * min_reps)
        tail = self.buf[-max_need:]
        n = len(tail)
        if n < max(min_reps * 2, min_span_tokens):
            return 0
        req_p1 = max(min_p1_reps, min_span_tokens)
        if n >= req_p1:
            last = tail[-1]
            if all(t == last for t in tail[-req_p1:]):
                return 1
        max_p = min(64, n // min_reps)
        for p in range(2, max_p + 1):
            reps = max(min_reps, (min_span_tokens + p - 1) // p) if min_span_tokens else min_reps
            if n < p * reps:
                continue
            unit = tail[n - p :]
            ok = True
            for k in range(2, reps + 1):
                if tail[n - k * p : n - (k - 1) * p] != unit:
                    ok = False
                    break
            if ok:
                return p
        return 0

    def push_and_check(self, tokens: list[int], mode: str, copy_source: list[int] | None = None) -> str | None:
        if not tokens:
            return None
        if mode == "code":
            return self._push_and_check_code(tokens)

        cfg = current()
        is_think = mode == "think"
        # Distinct URLs can repeat a long stem. Count a longer visible pattern
        # and require short-pattern repeats to be closer together.
        long_n = cfg.tg_long_n if is_think else cfg.tg_long_vis_n
        short_win = cfg.tg_short_win if is_think else cfg.tg_short_vis_win
        long_k = cfg.tg_long_think_k if is_think else cfg.tg_long_vis_k
        long_hard_k = cfg.tg_long_think_hard_k if is_think else cfg.tg_long_vis_hard_k
        long_nov_max = cfg.tg_long_think_nov_max if is_think else cfg.tg_long_vis_nov_max
        short_k = cfg.tg_short_think_k if is_think else cfg.tg_short_vis_k
        short_hard_k = (cfg.tg_short_hard_k + 4) if is_think else cfg.tg_short_hard_k
        triggered: str | None = None

        for tok in tokens:
            self.buf.append(tok)
            t = self.pos
            self.pos += 1
            blen = len(self.buf)

            if blen >= long_n:
                gram = tuple(self.buf[-long_n:])
                dq = self.long_occ.get(gram)
                if dq is None:
                    dq = collections.deque()
                    self.long_occ[gram] = dq
                cutoff = t - cfg.tg_long_win
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if not dq or t - dq[-1] >= long_n:
                    dq.append(t)
                    cnt = len(dq)
                    if triggered is None:
                        if cnt >= long_hard_k:
                            triggered = f"long_n{long_n}_k{cnt}"
                        elif cnt >= long_k and (not is_think or self.pos >= cfg.tg_long_think_min_tokens):
                            if self._novelty_ratio() < long_nov_max and (
                                not is_think or not self._copied_span(copy_source, t - dq[0] + long_n)
                            ):
                                triggered = f"long_lownov_n{long_n}_k{cnt}"

            if blen >= cfg.tg_short_n:
                gram = tuple(self.buf[-cfg.tg_short_n:])
                dq = self.short_occ.get(gram)
                if dq is None:
                    dq = collections.deque()
                    self.short_occ[gram] = dq
                cutoff = t - short_win
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if not dq or t - dq[-1] >= cfg.tg_short_n:
                    dq.append(t)
                    cnt = len(dq)
                    if triggered is None:
                        short_reason = None
                        if cnt >= short_hard_k and self._novelty_ratio() < cfg.tg_short_hard_nov_max:
                            short_reason = f"short_hard_n{cfg.tg_short_n}_k{cnt}"
                        elif cnt >= short_k and self._novelty_ratio() < cfg.tg_novelty_max:
                            short_reason = f"short_lownov_n{cfg.tg_short_n}_k{cnt}"
                        if short_reason and not self._copied_span(copy_source, t - dq[0] + cfg.tg_short_n):
                            triggered = short_reason

        if len(self.buf) > cfg.tg_long_win + 512:
            self.buf = self.buf[-cfg.tg_long_win:]
            lcut = self.pos - cfg.tg_long_win
            scut = self.pos - short_win
            self.long_occ = {k: v for k, v in self.long_occ.items() if v and v[-1] >= lcut}
            self.short_occ = {k: v for k, v in self.short_occ.items() if v and v[-1] >= scut}

        if triggered is None and self.pos >= 64:
            # A requested six-line copy can look periodic even after its last line.
            p = self._tail_periodic(min_reps=(8 if is_think else 7), min_p1_reps=32, min_span_tokens=64)
            if p:
                triggered = f"periodic_p{p}"
        return triggered

    def _copied_span(self, source: list[int] | None, length: int) -> bool:
        # The repeated prefix alone could also belong to a loop. Match the
        # entire span between repeats, including the distinct line endings.
        if not source or length > min(len(source), len(self.buf)):
            return False
        span = self.buf[-length:]
        start, end = 0, len(source) - length + 1
        while start < end:
            try:
                at = source.index(span[0], start, end)
            except ValueError:
                return False
            if source[at:at + length] == span:
                return True
            start = at + 1
        return False

    def _push_and_check_code(self, tokens: list[int]) -> str | None:
        cfg = current()
        triggered: str | None = None
        for tok in tokens:
            self.buf.append(tok)
            t = self.pos
            self.pos += 1
            if len(self.buf) >= cfg.tg_code_long_n:
                gram = tuple(self.buf[-cfg.tg_code_long_n:])
                dq = self.code_occ.get(gram)
                if dq is None:
                    dq = collections.deque()
                    self.code_occ[gram] = dq
                cutoff = t - cfg.tg_code_long_win
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if not dq or t - dq[-1] >= cfg.tg_code_long_n:
                    dq.append(t)
                    cnt = len(dq)
                    if cnt >= cfg.tg_code_long_k and triggered is None and self._novelty_ratio(256) < cfg.tg_code_novelty_max:
                        triggered = f"code_long_n{cfg.tg_code_long_n}_k{cnt}"

        if len(self.buf) > cfg.tg_code_long_win + 512:
            self.buf = self.buf[-cfg.tg_code_long_win:]
            ccut = self.pos - cfg.tg_code_long_win
            self.code_occ = {k: v for k, v in self.code_occ.items() if v and v[-1] >= ccut}

        if triggered is None and self.pos >= 128:
            p = self._tail_periodic(
                min_reps=cfg.tg_code_periodic_reps,
                min_p1_reps=cfg.tg_code_periodic_p1_reps,
                min_span_tokens=128,
            )
            if p:
                triggered = f"code_periodic_p{p}"
        return triggered


class _GuardState:
    __slots__ = (
        "phase",
        "forced_close",
        "think_tokens",
        "vis_tokens",
        "win",
        "stopped",
        "in_tool_call",
        "in_code_fence",
        "rescued_post_close",
    )

    def __init__(self, in_think: bool) -> None:
        self.phase: str = "think" if in_think else "visible"
        self.forced_close: bool = False
        self.think_tokens: int = 0
        self.vis_tokens: int = 0
        self.win: _PhaseWindow = _PhaseWindow()
        self.stopped: bool = False
        self.in_tool_call: bool = False
        self.in_code_fence: bool = False
        self.rescued_post_close: bool = False


def _detect_starts_in_think(r, emitted: list[int]) -> bool:
    cfg = current()
    prompt_ids = getattr(r, "prompt_ids", None) or ()
    tail_p = prompt_ids[-32:] if prompt_ids else ()
    if cfg.think_open_id in tail_p:
        last_open = -1
        last_close = -1
        for i, tid in enumerate(tail_p):
            if tid == cfg.think_open_id:
                last_open = i
            elif tid == cfg.think_close_id:
                last_close = i
        if last_open > last_close:
            return True
    out_head = getattr(r, "output_ids", ())[:16]
    if cfg.think_open_id in out_head or cfg.think_open_id in emitted:
        return True
    return False


def _log(r, msg: str) -> None:
    cfg = current()
    if cfg.think_guard_log:
        rid = getattr(r, "request_id", "?")
        print(f"think_guard: req={rid} {msg}", file=sys.stderr, flush=True)


def _latch_exact(r) -> None:
    params = getattr(r, "params", None)
    if params is not None and not getattr(params, "greedy", False) and getattr(params, "accept_soft", 0.0) > 0.0:
        params.accept_soft = 0.0


def think_close_bias(r) -> float:
    """Return the progressive </think> logit bias for request r (0.0 when inactive or below start threshold)."""
    cfg = current()
    if cfg.think_soft_bias <= 0.0:
        return 0.0
    params = getattr(r, "params", None)
    if params is None or getattr(params, "ignore_eos", False):
        return 0.0
    st: _GuardState | None = getattr(r, "_tg_v2", None)
    if st is None:
        # Works even when HIBANA_THINK_GUARD=0 by inspecting prompt/output_ids directly
        out_ids = getattr(r, "output_ids", ())
        if cfg.think_close_id in out_ids:
            return 0.0
        if not _detect_starts_in_think(r, []):
            return 0.0
        think_toks = len(out_ids)
    else:
        if st.phase != "think":
            return 0.0
        think_toks = st.think_tokens

    max_tok = getattr(params, "max_new_tokens", 0) or 0
    if max_tok >= 256:
        t_start = min(cfg.think_soft_start, int(cfg.think_soft_start_frac * max_tok))
        t_mid = min(cfg.think_soft_end, int(cfg.think_soft_end_frac * max_tok))
        t_firm = min(cfg.think_soft_firm_end, int(cfg.think_soft_firm_frac * max_tok))
    else:
        t_start = cfg.think_soft_start
        t_mid = cfg.think_soft_end
        t_firm = cfg.think_soft_firm_end
    if t_mid <= t_start:
        t_mid = t_start + 512
    if t_firm <= t_mid:
        t_firm = t_mid + 512
    if think_toks < t_start:
        return 0.0
    if think_toks <= t_mid:
        frac = (think_toks - t_start) / float(t_mid - t_start)
        return frac * cfg.think_soft_bias
    firm = max(cfg.think_soft_bias, cfg.think_soft_firm_bias)
    frac2 = min(1.0, (think_toks - t_mid) / float(t_firm - t_mid))
    return cfg.think_soft_bias + frac2 * (firm - cfg.think_soft_bias)


def _push_visible_tokens(st: _GuardState, tokens: list[int], source: list[int] | None) -> tuple[str | None, str]:
    cfg = current()
    seg: list[int] = []

    def _cur_ctx() -> tuple[str, str]:
        if st.in_code_fence:
            return "code", "code_fence"
        return "prose", "prose"

    for tok in tokens:
        if tok in cfg.code_fence_ids:
            if seg:
                mode, ctx = _cur_ctx()
                rep = st.win.push_and_check(seg, mode=mode, copy_source=source)
                seg.clear()
                if rep is not None:
                    return rep, ctx
            st.in_code_fence = not st.in_code_fence
            st.win = _PhaseWindow()
            continue

        seg.append(tok)

    if seg:
        mode, ctx = _cur_ctx()
        rep = st.win.push_and_check(seg, mode=mode, copy_source=source)
        if rep is not None:
            return rep, ctx
    _, ctx = _cur_ctx()
    return None, ctx


def _track_tool_round(st: _GuardState, tokens: list[int]) -> None:
    cfg = current()
    for tok in tokens:
        if tok == cfg.tool_open_id:
            st.in_tool_call = True
            st.in_code_fence = False
            st.win = _PhaseWindow()
        elif tok == cfg.tool_close_id:
            st.in_tool_call = False
            st.win = _PhaseWindow()
        if st.phase == "think":
            st.think_tokens += 1
            if tok == cfg.think_close_id and not st.in_tool_call:
                st.phase = "visible"
        else:
            st.vis_tokens += 1


def apply_think_guard(r, emitted: list[int], enabled_override: bool | None = None) -> list[int]:
    cfg = current()
    enabled = cfg.think_guard if enabled_override is None else enabled_override
    if not enabled or not emitted:
        return emitted

    st: _GuardState | None = getattr(r, "_tg_v2", None)
    if st is None:
        st = _GuardState(_detect_starts_in_think(r, emitted))
        r._tg_v2 = st
        # Prefill can emit the first token before the speculative guard runs.
        initial = getattr(r, "output_ids", ()) or ()
        if cfg.tool_open_id in initial:
            _track_tool_round(st, initial)

    if st.stopped:
        return emitted

    if st.in_tool_call or cfg.tool_open_id in emitted:
        _track_tool_round(st, emitted)
        return emitted

    params = getattr(r, "params", None)
    max_tok = (getattr(params, "max_new_tokens", 0) or 0) if params is not None else 0
    stops = (getattr(params, "stop_token_ids", ()) or ()) if params is not None else ()
    ignore_eos = bool(getattr(params, "ignore_eos", False)) if params is not None else False
    out_len = len(getattr(r, "output_ids", ())) + len(emitted)

    if st.phase == "think" and cfg.think_close_id in emitted:
        idx = emitted.index(cfg.think_close_id)
        st.think_tokens += idx + 1
        st.phase = "visible"
        st.in_tool_call = False
        st.in_code_fence = False
        st.win = _PhaseWindow()
        tail_vis = emitted[idx + 1 :]
        if tail_vis:
            st.vis_tokens += len(tail_vis)
            _push_visible_tokens(st, tail_vis, getattr(r, "prompt_ids", None))
        return emitted

    if st.phase == "think":
        st.think_tokens += len(emitted)
        # 1. Rescue premature EOS inside <think>
        if (
            not ignore_eos
            and not st.forced_close
            and emitted[-1] in stops
            and st.think_tokens >= 64
            and (max_tok == 0 or (max_tok - out_len) >= 64)
        ):
            out = list(emitted)
            out[-1] = cfg.think_close_id
            st.phase = "visible"
            st.forced_close = True
            st.in_tool_call = False
            st.in_code_fence = False
            st.win = _PhaseWindow()
            _latch_exact(r)
            _log(r, f"type=premature_eos rescued premature EOS inside <think> at out_len={out_len}")
            return out

        # 2. Thinking budget cap (last line of defense, waits up to cfg.think_budget_grace tokens for newline/sentence end)
        budget_hit = False
        if getattr(params, "thinking_budget", None) is None:
            budget = cfg.think_max_tokens
            if max_tok >= 64:
                budget = min(max(32, int(cfg.think_budget_frac * max_tok)), cfg.think_max_tokens)
                if out_len >= budget:
                    if (emitted[-1] in _BOUNDARY_IDS) or (out_len >= budget + cfg.think_budget_grace) or (max_tok - out_len <= 64):
                        budget_hit = True
            elif st.think_tokens >= cfg.think_max_tokens:
                if (emitted[-1] in _BOUNDARY_IDS) or (st.think_tokens >= cfg.think_max_tokens + cfg.think_budget_grace):
                    budget_hit = True

        # 3. Multi-scale repetition check inside <think>
        rep_reason = st.win.push_and_check(emitted, mode="think", copy_source=getattr(r, "prompt_ids", None))

        if budget_hit or rep_reason is not None:
            out = list(emitted)
            if emitted[-1] not in stops or not st.forced_close:
                out[-1] = cfg.think_close_id
                st.phase = "visible"
                st.forced_close = True
                st.in_tool_call = False
                st.in_code_fence = False
                st.win = _PhaseWindow()
                if rep_reason is not None:
                    _latch_exact(r)
                    _log(r, f"type=think_rep closed <think> on {rep_reason} at out_len={out_len}")
                else:
                    _log(r, f"type=budget closed <think> on budget(out={out_len},max={max_tok})")
                return out
        return emitted

    # Visible phase: rescue immediate empty EOS right after a forced budget close
    if not ignore_eos and emitted[-1] in stops:
        if (
            st.forced_close
            and not st.rescued_post_close
            and st.vis_tokens + len(emitted) <= 8
            and (max_tok == 0 or (max_tok - out_len) >= 64)
        ):
            out = list(emitted)
            out[-1] = _NL2_ID
            st.rescued_post_close = True
            st.vis_tokens += len(emitted)
            _log(r, f"type=post_close_eos rescued immediate empty EOS after forced </think> at out_len={out_len}")
            return out
        st.stopped = True
        return emitted

    st.vis_tokens += len(emitted)
    rep_reason, ctx = _push_visible_tokens(st, emitted, getattr(r, "prompt_ids", None))
    if rep_reason is not None:
        if not ignore_eos:
            eos_id = int(stops[0]) if stops else cfg.think_eos_id
            out = list(emitted)
            out[-1] = eos_id
            r._repetition_stop_token = eos_id
            st.stopped = True
            _log(r, f"type=visible_rep ctx={ctx} stopped visible repetition loop on {rep_reason} at out_len={out_len}")
            return out
        _latch_exact(r)
    return emitted
