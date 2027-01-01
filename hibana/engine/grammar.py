"""Constrained output: a request's grammar as token masks, with speculative decoding.

A request may carry a `Constraint` (SamplingParams.constraint): a compiled xgrammar grammar for a JSON schema, any
JSON, or forced tool calls. Its `Request` owns a `GrammarState`, which advances on every emitted token (`push`) and
supplies the allowed-token mask wherever a token is chosen:

- plain sampling (first token after prefill, decode): the mask of the current state (`Sampler.sample`);
- a speculative round: after verification, the drafted tokens are walked through the grammar on the host, one mask
  per verified row (the state after the drafted prefix before it), the target's logits for those rows are masked,
  and acceptance runs on the masked logits. A drafted token the grammar forbids is never the masked argmax (nor has
  target probability), so acceptance stops there and the correction comes from the masked row. Drafting and the
  verify graphs are unchanged.

Reasoning is free: when the output starts inside a thinking block, the grammar applies from the first token after
`</think>`. A template whose model opens the block itself (Mistral's `[THINK]`) gives an open start instead: the first
token may be `think_start`, else the grammar applies from it. The grammar allows leading whitespace and, once
complete, only the stop tokens.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, replace

import torch
import xgrammar as xgr

ROLLBACK = 64  # drafted tokens a walk may take back (a verify block is at most 16)
# xgrammar prints U+0080-U+00FF as `\xHH` in EBNF, whose parser greedily consumes following hex digits
# (e.g. `\xfdda` -> U+FDDA). Fixed-width `\u00HH` avoids merging with trailing `[0-9a-fA-F]`.
_HEX_ESCAPE = re.compile(r"(?<!\\)((?:\\\\)*)\\x([0-9a-fA-F]{2})")
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Constraint:
    """What a request's output must match. `compiled` is shareable; each request builds its own matcher from it.
    `ebnf` is what it was compiled from: a compiled grammar does not pickle, so a constraint reaches the other
    tensor-parallel ranks as its source and compiles there again (`Grammars.recompile`), as SGLang's ranks do."""
    compiled: object  # xgrammar.CompiledGrammar
    kind: str  # "json_schema", "json_object" or "tool_call" (reported, and for tests)
    armed: bool = True  # False: the output starts inside a thinking block; the grammar starts after `think_end`
    think_end: int | None = None
    ebnf: str = ""
    think_start: int | None = None  # with armed False: the first token may open the block, else the grammar starts

    def __reduce__(self):
        return Constraint, (None, self.kind, self.armed, self.think_end, self.ebnf, self.think_start)


class GrammarState:
    """One request's position in its grammar."""

    def __init__(self, constraint: Constraint):
        self.matcher = xgr.GrammarMatcher(constraint.compiled, max_rollback_tokens=ROLLBACK)
        self.armed = constraint.armed
        self.think_end = constraint.think_end
        self.think_start = None if constraint.armed else constraint.think_start  # set until the first token

    def _opens(self, token: int) -> bool:
        """The first token of an open start: True if it opens the thinking block, else the grammar applies from it."""
        opens, self.think_start = token == self.think_start, None
        self.armed = not opens
        return opens

    def accept(self, token: int) -> bool:
        """Advance by one emitted token; False if the grammar forbids it (the request is then finished)."""
        if self.think_start is not None and self._opens(token):
            return True
        if not self.armed:
            if token == self.think_end:
                self.armed = True
            return True
        try:
            return self.matcher.accept_token(token)
        except Exception:  # noqa: BLE001 - a grammar failure ends this request, never the engine
            log.exception("grammar matcher failed to accept token %d", token)
            return False

    def fill(self, bitmask: torch.Tensor, row: int) -> None:
        """The allowed next tokens into bitmask[row] (int32 words, bit i of word w is token 32w + i)."""
        if self.think_start is not None:  # the grammar's first tokens or think_start
            self.matcher.fill_next_token_bitmask(bitmask, row)
            word, bit = divmod(self.think_start, 32)
            value = (int(bitmask[row, word]) & 0xFFFFFFFF) | (1 << bit)
            bitmask[row, word] = value - (1 << 32) if value >= 1 << 31 else value
        elif self.armed and not self.matcher.is_terminated():
            self.matcher.fill_next_token_bitmask(bitmask, row)
        else:  # thinking, or the grammar already took its stop token (the request ends with it)
            bitmask[row].fill_(-1)

    def fill_draft(self, drafted: list[int], bitmask: torch.Tensor, row: int) -> None:
        """Masks for a verify block: row + j gets the state after drafted[:j], for j = 0 .. len(drafted). Rows after
        the first drafted token the grammar forbids allow everything (acceptance never reaches them). The state is
        restored afterwards."""
        armed, think_start, taken = self.armed, self.think_start, 0
        for j in range(len(drafted) + 1):
            self.fill(bitmask, row + j)
            if j == len(drafted):
                break
            token = drafted[j]
            if self.think_start is not None and self._opens(token):
                continue
            if not self.armed:
                if token == self.think_end:
                    self.armed = True
                continue
            if not self.matcher.accept_token(token):
                bitmask[row + j + 1:row + len(drafted) + 1].fill_(-1)
                break
            taken += 1
            if self.matcher.is_terminated():  # a drafted stop token: the output would end here
                bitmask[row + j + 1:row + len(drafted) + 1].fill_(-1)
                break
        if taken:
            self.matcher.rollback(taken)
        self.armed, self.think_start = armed, think_start


@dataclass(frozen=True)
class TokenBan:
    """Tokens a request may never emit, with everything else allowed. It has no position to track, so the request uses
    the constraint itself where others keep a GrammarState."""
    tokens: tuple[int, ...]

    def accept(self, token: int) -> bool:
        return token not in self.tokens

    def fill(self, bitmask: torch.Tensor, row: int) -> None:
        self.fill_draft([], bitmask, row)

    def fill_draft(self, drafted: list[int], bitmask: torch.Tensor, row: int) -> None:
        rows = bitmask[row:row + len(drafted) + 1]
        rows.fill_(-1)
        for t in self.tokens:
            rows[:, t // 32] &= ~torch.tensor(1 << t % 32).to(torch.int32)


def host_bitmask(rows: int, vocab: int) -> torch.Tensor:
    """An all-allowed host bitmask for `rows` rows, in pinned memory when there is a GPU: a copy from pageable memory
    waits for all queued GPU work (the verify graph) before the host can queue the masking and acceptance."""
    mask = torch.empty((rows, (vocab + 31) // 32), dtype=torch.int32, pin_memory=torch.cuda.is_available())
    return mask.fill_(-1)


def apply_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> None:
    """Set the logits of forbidden tokens to -inf in place. logits [rows, V] on any device; bitmask [rows, W] int32."""
    rows, vocab = logits.shape
    # Bytes of the little-endian words: byte c holds tokens 8c .. 8c + 7, bit i of it token 8c + i.
    data = bitmask.contiguous().view(torch.uint8).to(logits.device, non_blocking=True)
    shifts = torch.arange(8, device=logits.device, dtype=torch.uint8)
    allowed = ((data.unsqueeze(-1) >> shifts) & 1).view(rows, -1)[:, :vocab].bool()
    logits.masked_fill_(~allowed, float("-inf"))


def sample_masks(reqs, vocab: int) -> torch.Tensor | None:
    """Host bitmask [len(reqs), W] for one token per request, or None when no request is constrained."""
    if not any(getattr(r, "grammar", None) is not None for r in reqs):
        return None
    bitmask = host_bitmask(len(reqs), vocab)
    for i, r in enumerate(reqs):
        if r.grammar is not None:
            _guarded(r, lambda: r.grammar.fill(bitmask, i), bitmask[i:i + 1])
    return bitmask


def verify_masks(reqs, drafted: list[list[int]], vocab: int) -> torch.Tensor | None:
    """Host bitmask [b * (k + 1), W] for a verify block, or None when no request is constrained."""
    if not any(getattr(r, "grammar", None) is not None for r in reqs):
        return None
    s = len(drafted[0]) + 1
    bitmask = host_bitmask(len(reqs) * s, vocab)
    for i, r in enumerate(reqs):
        if r.grammar is not None:
            _guarded(r, lambda: r.grammar.fill_draft(drafted[i], bitmask, i * s), bitmask[i * s:(i + 1) * s])
    return bitmask


def _guarded(req, fill, rows: torch.Tensor) -> None:
    """Run a mask fill; on a grammar failure leave the request's rows unmasked (its next token then fails the
    grammar and finishes it with reason "grammar") instead of failing the engine step for every request."""
    try:
        fill()
    except Exception:  # noqa: BLE001
        log.exception("grammar mask failed for request %s", getattr(req, "request_id", "?"))
        rows.fill_(-1)


class Grammars:
    """Builds constraints for one tokenizer: xgrammar's tokenizer table and compiler, made on first use, and
    compiled grammars cached by their source."""

    # Whitespace is bounded: before the output (the newlines after </think>) and in each run inside JSON. Unbounded
    # whitespace let a sampled request drift into it until max_tokens (Flash-Next, t=0.7).
    WS = "root ::= [ \\t\\n]{0,4}"
    MAX_WS = 24  # one JSON whitespace run: a newline and deep indentation

    def __init__(self, vocab: list[str] | list[bytes | str], vocab_size: int, stop_ids, think_end: int | None,
                 byte_level: bool = True, tool_vocab: list[bytes | str] | None = None, think_start: int | None = None):
        """vocab: token strings by id, byte-level BPE encoded (Qwen) or raw bytes/plain text (byte_level=False).
        think_start: the token that opens a thinking block, for an open start (Constraint.think_start)."""
        self._vocab, self.vocab_size, self.stop_ids, self.think_end = vocab, vocab_size, list(stop_ids), think_end
        self.think_start = think_start
        self.byte_level = byte_level
        self._tool_vocab = tool_vocab
        self._compiler = None
        self._tool_compiler = None
        self._lock = threading.Lock()

    @classmethod
    def from_tekken(cls, tokenizer, vocab_size: int, stop_ids) -> "Grammars":
        """`tokenizer` is a `TekkenTokenizer` or its `_tok` adapter (`VocabType.RAW`)."""
        adapter = getattr(tokenizer, "_tok", tokenizer)
        vocab = adapter.raw_vocab()
        tool_vocab = adapter.raw_vocab(("[TOOL_CALLS]", "[ARGS]"))
        return cls(vocab, vocab_size, stop_ids, adapter.token_to_id("[/THINK]"),
                   byte_level=False, tool_vocab=tool_vocab, think_start=adapter.token_to_id("[THINK]"))

    @classmethod
    def from_tokenizer(cls, tokenizer, vocab_size: int, stop_ids) -> "Grammars":
        """`tokenizer` is a `tokenizers.Tokenizer` (byte-level BPE, as Qwen's) or a Tekken adapter."""
        if getattr(tokenizer, "is_tekken", False):
            return cls.from_tekken(tokenizer, vocab_size, stop_ids)
        ids = tokenizer.get_vocab(with_added_tokens=True)
        vocab = [""] * (max(ids.values()) + 1)
        for text, i in ids.items():
            vocab[i] = text
        return cls(vocab, vocab_size, stop_ids, tokenizer.token_to_id("</think>"))

    @property
    def compiler(self):
        with self._lock:
            if self._compiler is None:
                kind = xgr.VocabType.BYTE_LEVEL if self.byte_level else xgr.VocabType.RAW
                info = xgr.TokenizerInfo(self._vocab, vocab_type=kind, vocab_size=self.vocab_size,
                                         stop_token_ids=self.stop_ids, add_prefix_space=False)
                self._compiler = xgr.GrammarCompiler(info, cache_enabled=True)
            return self._compiler

    @property
    def tool_compiler(self):
        if self._tool_vocab is None:
            return self.compiler
        with self._lock:
            if self._tool_compiler is None:
                info = xgr.TokenizerInfo(self._tool_vocab, vocab_type=xgr.VocabType.RAW, vocab_size=self.vocab_size,
                                         stop_token_ids=self.stop_ids, add_prefix_space=False)
                self._tool_compiler = xgr.GrammarCompiler(info, cache_enabled=True)
            return self._tool_compiler

    def _compile(self, grammar, kind: str, armed: bool) -> Constraint:
        ebnf = _HEX_ESCAPE.sub(r"\1\\u00\2", str(xgr.Grammar.concat(xgr.Grammar.from_ebnf(self.WS), grammar)))
        return Constraint(self.compiler.compile_grammar(ebnf), kind, armed, self.think_end, ebnf)

    def recompile(self, constraint: Constraint) -> Constraint:
        """A constraint received from the primary tensor-parallel rank, compiled here from its source."""
        return replace(constraint, compiled=self.compiler.compile_grammar(constraint.ebnf))

    def json_schema(self, schema: dict, armed: bool) -> Constraint:
        try:
            grammar = xgr.Grammar.from_json_schema(json.dumps(schema), any_whitespace=True, max_whitespace_cnt=self.MAX_WS)
        except Exception as exc:  # noqa: BLE001 - xgrammar raises RuntimeError for schemas it cannot compile
            raise ValueError(f"unsupported JSON schema: {exc}") from exc
        return self._compile(grammar, "json_schema", armed)

    def json_object(self, armed: bool) -> Constraint:
        # any JSON object (OpenAI's json_object), with the same whitespace bound
        grammar = xgr.Grammar.from_json_schema(json.dumps({"type": "object"}), any_whitespace=True, strict_mode=False,
                                               max_whitespace_cnt=self.MAX_WS)
        return self._compile(grammar, "json_object", armed)

    def tool_call(self, tools: list[dict], name: str | None, armed: bool) -> Constraint:
        """Tool-call grammar: Mistral `[TOOL_CALLS]name[ARGS]{...}` on Tekken, or Qwen3.8 XML blocks."""
        if self._tool_vocab is not None:
            specs = []
            for tool in tools:
                fn = tool.get("function", tool)
                fn_name = fn.get("name") if isinstance(fn, dict) else None
                if not isinstance(fn_name, str) or not fn_name:
                    raise ValueError("each tool definition must include a non-empty function name")
                if name is not None and fn_name != name:
                    continue
                schema = fn.get("parameters") or {"type": "object"}
                try:
                    specs.append(xgr.structural_tag.SequenceFormat(elements=[
                        xgr.structural_tag.TokenFormat(token="[TOOL_CALLS]"),
                        xgr.structural_tag.ConstStringFormat(value=fn_name),
                        xgr.structural_tag.TokenFormat(token="[ARGS]"),
                        xgr.structural_tag.JSONSchemaFormat(json_schema=schema),
                    ]))
                except Exception as exc:  # noqa: BLE001 - xgrammar raises RuntimeError/ValidationError on bad schemas
                    raise ValueError(f"unsupported tool schema for {fn_name!r}: {exc}") from exc
            if not specs:
                raise ValueError(f"tool_choice names {name!r}, which is not among the tools")
            one = specs[0] if len(specs) == 1 else xgr.structural_tag.OrFormat(elements=specs)
            fmt = one if name is not None else xgr.structural_tag.PlusFormat(content=one)
            try:
                st = xgr.StructuralTag(format=fmt)
                compiled = self.tool_compiler.compile_structural_tag(st)
            except Exception as exc:  # noqa: BLE001 - xgrammar raises RuntimeError for unsupported tool schemas
                raise ValueError(f"unsupported tool schema: {exc}") from exc
            return Constraint(compiled, "tool_call", armed, self.think_end)
        calls = []
        for tool in tools:
            fn = tool.get("function", tool)
            if name is not None and fn.get("name") != name:
                continue
            params = list(((fn.get("parameters") or {}).get("properties") or {}))
            pname = " | ".join(_ebnf_string(p) for p in params) or '""'
            param = (f'"<parameter=" ({pname}) ">\\n" value "\\n</parameter>\\n"') if params else '""'
            calls.append(f'"<tool_call>\\n<function={_ebnf_body(fn["name"])}>\\n" ({param})* "</function>\\n</tool_call>"')
        if not calls:
            raise ValueError(f"tool_choice names {name!r}, which is not among the tools")
        call = " | ".join(f"({c})" for c in calls)
        root = "root ::= call" if name is not None else 'root ::= call ([ \\n]* call)*'
        ebnf = f'{root}\ncall ::= {call}\nvalue ::= ([^<] | "<" [^/])*'
        return self._compile(xgr.Grammar.from_ebnf(ebnf), "tool_call", armed)


def _ebnf_body(text: str) -> str:
    return json.dumps(text)[1:-1]


def _ebnf_string(text: str) -> str:
    return json.dumps(text)
