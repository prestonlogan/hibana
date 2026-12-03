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

