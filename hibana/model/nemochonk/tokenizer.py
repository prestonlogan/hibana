# SPDX-License-Identifier: Apache-2.0
"""Tekken v15 tokenizer (`tekken.json`) and Mistral v15 chat formatter without `transformers` or `mistral_common`."""

from __future__ import annotations

import base64
import heapq
import json
import math
import threading
from array import array
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import regex

THINKING_OFF_EFFORT = "low"  # the model has no off level (low, high, max); thinking off asks for the cheapest one
# Tekken v15's pre-tokenizer. Its digit rule splits a digit run into 1-3 digits then threes from the left, with a
# lookahead over the rest of the run: quadratic in the run's length, so `_chunks` splits runs itself.
_V15_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Every Tekken special token starts with "[" or "<". The template writes request text with them swapped for private-use
# characters, so no control token matches inside it (mistral_common encodes it as plain text); one char for one.
_ESCAPE, UNESCAPE = {ord("["): "\ue001", ord("<"): "\ue002"}, {ord("\ue001"): "[", ord("\ue002"): "<"}
# A plain segment (the text between special tokens) encodes the same in every prompt, so `encode` keeps the ids of those
# of 256 characters or more (at most 65,536 under the 16M-character bound, about 50 MB), least recently used out: the
# next turn of a 245K-token conversation encodes in 0.012 s instead of 0.26 s, on the server's event loop.
_MEMO_MIN_CHARS, _MEMO_CHARS = 256, 16 << 20


class _RenderedPrompt(str):
    """String returned by MistralChatTemplate.render(); preserves itself across media.Markers split/replace so raw
    encode() / /v1/completions never mutates literal U+E001/U+E002 characters."""

    def split(self, sep: str | None = None, maxsplit: int = -1) -> list[_RenderedPrompt]:
        return [_RenderedPrompt(p) for p in super().split(sep, maxsplit)]

    def replace(self, old: str, new: str, count: int = -1) -> _RenderedPrompt:
        return _RenderedPrompt(super().replace(old, new, count))


class _SegmentMemo:
    """Token ids by (plain segment, unescaped), least recently used out past `max_chars` characters of segments;
    shared by a tokenizer and its `without_specials` views, whose plain segments encode alike."""

    def __init__(self, max_chars: int):
        self.max_chars, self.chars = max_chars, 0
        self.ids: OrderedDict[tuple[str, bool], array] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: tuple[str, bool]) -> array | None:
        with self.lock:
            hit = self.ids.get(key)
            if hit is not None:
                self.ids.move_to_end(key)
            return hit

    def put(self, key: tuple[str, bool], ids: list[int]) -> None:
        if len(key[0]) > self.max_chars:
            return
        with self.lock:
            if key in self.ids:
                return
            self.ids[key] = array("i", ids)
            self.chars += len(key[0])
            while self.chars > self.max_chars and self.ids:
                (seg, _), _ = self.ids.popitem(last=False)
                self.chars -= len(seg)


def _byte_pair_merge(piece: bytes, ranks: dict[bytes, int]) -> tuple[bytes, ...]:
    """Tiktoken-equivalent byte-pair merge over `piece` using `ranks`: the lowest-ranked pair first, the leftmost on
    ties. A heap of (rank, start) keeps a long chunk at O(n log n) where rescanning the pairs per merge is O(n^2)."""
    if piece in ranks or len(piece) <= 1:
        return (piece,) if piece else ()
    n, get = len(piece), ranks.get
    nxt, prv = list(range(1, n + 1)), list(range(-1, n - 1))  # the parts as a linked list of their start offsets
    heap = [(rank, i) for i in range(n - 1) if (rank := get(piece[i : i + 2])) is not None]
    heapq.heapify(heap)
    while heap:
        rank, i = heapq.heappop(heap)
        j = nxt[i]  # n once part i was merged into the part before it
        # A rank names one byte string, so the entry is stale unless the pair starting at i still has its rank.
        if j == n or get(piece[i : nxt[j]]) != rank:
            continue
        k = nxt[i] = nxt[j]
        nxt[j] = n
        if k < n:
            prv[k] = i
            if (rank := get(piece[i : nxt[k]])) is not None:
                heapq.heappush(heap, (rank, i))
        if (p := prv[i]) >= 0 and (rank := get(piece[p:k])) is not None:
            heapq.heappush(heap, (rank, p))
    parts, i = [], 0
    while i < n:
        parts.append(piece[i : nxt[i]])
        i = nxt[i]
    return tuple(parts)


def _byte_to_char_spans(chunk: str, chunk_bytes: bytes) -> tuple[list[int], list[int]]:
    n = len(chunk_bytes)
    starts, ends, b = [0] * (n + 1), [0] * (n + 1), 0
    for ci, ch in enumerate(chunk):
        blen = len(ch.encode("utf-8"))
        starts[b : b + blen] = [ci] * blen
        ends[b : b + blen] = [ci + 1] * blen
        b += blen
    starts[b] = ends[b] = len(chunk)
    return starts, ends


class _TekkenAdapter:
    """`tokenizers.Tokenizer`-compatible adapter consumed by `engine/grammar.py`."""

    is_tekken = True

    def __init__(self, tok: TekkenTokenizer):
        self._owner, self.vocab_size, self.num_special_tokens = tok, tok.vocab_size, tok.num_special_tokens

    def token_to_id(self, token: str) -> int | None:
        return self._owner.token_to_id(token)

    def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]:
        return self._owner.get_vocab(with_added_tokens=with_added_tokens)

    def raw_vocab(self, include_tokens: tuple[str, ...] = ()) -> list[bytes | str]:
        """Vocab table of length `vocab_size` for `xgrammar.TokenizerInfo(VocabType.RAW)`."""
        vocab: list[bytes | str] = [""] * self.vocab_size
        if include_tokens:
            keep = set(include_tokens)
            for tid, s in self._owner._special_id_to_str.items():
                if s in keep and tid < self.vocab_size:
                    vocab[tid] = s
        offset = self.num_special_tokens
        for rank, raw in enumerate(self._owner._id_to_bytes):
            if (tid := offset + rank) < self.vocab_size:
                vocab[tid] = raw
        return vocab


class TekkenTokenizer:
    """Direct reader and BPE encoder/decoder for Mistral `tekken.json`."""

    def __init__(self, snap: Path, text_tokens: tuple[str, ...] = ()):
        data = json.loads((snap / "tekken.json" if snap.is_dir() else snap).read_text(encoding="utf-8"))
        cfg = data["config"]
        self.version = str(cfg.get("version", "v15"))
        self.num_special_tokens = int(cfg["default_num_special_tokens"])
        self.vocab_size = int(cfg["num_vocab_tokens"])
        self._pattern = regex.compile(cfg["pattern"])
        self._digit_runs = regex.compile(r"\p{N}+") if cfg["pattern"] == _V15_PATTERN else None

        self._special_id_to_str: dict[int, str] = {}
        self._special_str_to_id: dict[str, int] = {}
        for entry in data.get("special_tokens", ()):
            rank, token_str = int(entry["rank"]), entry["token_str"]
            self._special_id_to_str[rank] = token_str
            self._special_str_to_id.setdefault(token_str, rank)
        # Added special tokens (e.g. [THINK], [TOOL_CALLS]) decoded as text even when `skip_special_tokens=True`,
        # matching `SnapshotTokenizer.text_tokens`, so real EOS (id 2) is dropped by token ID while parser tags survive.
        self._text_token_ids: frozenset[int] = frozenset(
            self._special_str_to_id[t] for t in text_tokens if t in self._special_str_to_id
        )

        bpe_entries = sorted(data["vocab"], key=lambda e: int(e["rank"]))
        self._id_to_bytes = [base64.b64decode(e["token_bytes"]) for e in bpe_entries]
        self._ranks = {raw: rank for rank, raw in enumerate(self._id_to_bytes)}
        self._token_strs = [e.get("token_str") or raw.decode("utf-8", errors="replace") for e, raw in zip(bpe_entries, self._id_to_bytes)]

        @lru_cache(maxsize=16384)
        def _bpe_cached(piece: bytes) -> tuple[bytes, ...]:
            return _byte_pair_merge(piece, self._ranks)

        self._bpe_cached = _bpe_cached
        self._memo = _SegmentMemo(_MEMO_CHARS)
        self._disabled_specials: frozenset[int] = frozenset()
        self._special_re = self._compile_special_re(self._disabled_specials)
        self._tok = _TekkenAdapter(self)
        self.bos_token_id = self._special_str_to_id.get("<s>")
        self.eos_token_id = self._special_str_to_id.get("</s>")

    def _compile_special_re(self, disabled: frozenset[int]) -> regex.Pattern | None:
        active = sorted((s for tid, s in self._special_id_to_str.items() if tid not in disabled and s), key=len, reverse=True)
        return regex.compile("|".join(regex.escape(s) for s in active)) if active else None

    def _bpe_parts(self, piece: bytes) -> tuple[bytes, ...]:
        if piece in self._ranks:
            return (piece,)
        return self._bpe_cached(piece) if len(piece) <= 128 else _byte_pair_merge(piece, self._ranks)

    def token_to_id(self, token: str) -> int | None:
        if token in self._special_str_to_id:
            return self._special_str_to_id[token]
        rank = self._ranks.get(token.encode("utf-8"))
        return None if rank is None else self.num_special_tokens + rank

    def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]:
        offset = self.num_special_tokens
        vocab = {}
        for rank, s in enumerate(self._token_strs):
            vocab.setdefault(s, offset + rank)
        if with_added_tokens:
            vocab.update({s: tid for tid, s in self._special_id_to_str.items()})
        return vocab

    def without_specials(self, ids: set[int | None]) -> TekkenTokenizer:
        """Return a view of this tokenizer whose `ids` match as ordinary text in `encode`."""
        disabled = self._disabled_specials | frozenset(i for i in ids if i is not None)
        out = TekkenTokenizer.__new__(TekkenTokenizer)
        out.__dict__.update(self.__dict__)
        out._disabled_specials = disabled
        out._special_re = out._compile_special_re(disabled)
        return out

    def _chunks(self, text: str):
        """(start, chunk) as the pattern's matches. Only digits match a digit rule, and no rule looks past one character
        but the digit rule, so the text between runs is matched with the next run's first digit after it."""
        if self._digit_runs is None:
            yield from ((m.start(), m.group(0)) for m in self._pattern.finditer(text))
            return
        pos = 0
        for run in self._digit_runs.finditer(text):
            a, b = run.span()
            for m in self._pattern.finditer(text, pos, a + 1):
                if m.start() >= a:
                    break
                yield m.start(), m.group(0)
            cut = a + ((b - a) % 3 or 3)
            yield a, text[a:cut]
            for i in range(cut, b, 3):
                yield i, text[i:i + 3]
            pos = b
        for m in self._pattern.finditer(text, pos):
            yield m.start(), m.group(0)

    def _encode_plain(
        self, text: str, base_offset: int, ids: list[int], offsets: list[tuple[int, int]] | None, *, unescape: bool = False
    ) -> None:
        shift, ranks = self.num_special_tokens, self._ranks
        if unescape:
            text = text.translate(UNESCAPE)
        for start, chunk in self._chunks(text):
            chunk_bytes = chunk.encode("utf-8")
            parts = self._bpe_parts(chunk_bytes)
            if offsets is None:
                ids.extend(shift + ranks[p] for p in parts)
                continue
            c_start, b = base_offset + start, 0
            if len(chunk_bytes) == len(chunk):
                for p in parts:
                    ids.append(shift + ranks[p])
                    offsets.append((c_start + b, c_start + b + (blen := len(p))))
                    b += blen
            else:
                b_starts, b_ends = _byte_to_char_spans(chunk, chunk_bytes)
                for p in parts:
                    ids.append(shift + ranks[p])
                    offsets.append((c_start + b_starts[b], c_start + b_ends[b + (blen := len(p)) - 1]))
                    b += blen

    def _encode_plain_memo(self, seg: str, ids: list[int], unescape: bool) -> None:
        """`_encode_plain` without offsets, from the memo when `seg` is long enough and was encoded before."""
        if len(seg) < _MEMO_MIN_CHARS:
            self._encode_plain(seg, 0, ids, None, unescape=unescape)
            return
        key = (seg, unescape)
        hit = self._memo.get(key)
        if hit is None:
            hit = []
            self._encode_plain(seg, 0, hit, None, unescape=unescape)
            self._memo.put(key, hit)
        ids.extend(hit)

    def encode_with_boundary(self, text: str, at: int) -> tuple[list[int], int | None]:
        """`encode`, and the index of the special token that starts at character `at` (where a chat message starts:
        [INST], [TOOL_RESULTS], ...), None when none starts there."""
        if not text:
            return [], None
        if at >= 0 and (self._special_re is None or self._special_re.match(text, at) is None):
            return [], None
        ids: list[int] = []
        found = None
        unescape = isinstance(text, _RenderedPrompt)
        if self._special_re is None:
            self._encode_plain_memo(text, ids, unescape)
            return ids, None
        pos = 0
        for m in self._special_re.finditer(text):
            start, end = m.span()
            if start > pos:
                self._encode_plain_memo(text[pos:start], ids, unescape)
            if start == at:
                found = len(ids)
            ids.append(self._special_str_to_id[m.group(0)])
            pos = end
        if pos < len(text):
            self._encode_plain_memo(text[pos:], ids, unescape)
        return ids, found

    def _encode_segments(self, text: str, offsets: list[tuple[int, int]] | None) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        unescape = isinstance(text, _RenderedPrompt)
        if self._special_re is None:
            self._encode_plain(text, 0, ids, offsets, unescape=unescape)
            return ids
        pos = 0
        for m in self._special_re.finditer(text):
            start, end = m.span()
            if start > pos:
                self._encode_plain(text[pos:start], pos, ids, offsets, unescape=unescape)
            ids.append(self._special_str_to_id[m.group(0)])
            if offsets is not None:
                offsets.append((start, end))
            pos = end
        if pos < len(text):
            self._encode_plain(text[pos:], pos, ids, offsets, unescape=unescape)
        return ids

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        offsets: list[tuple[int, int]] = []
        return self._encode_segments(text, offsets), offsets

    def encode(self, text: str) -> list[int]:
        return self.encode_with_boundary(text, -1)[0]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out, buf, n_spec, id_to_bytes, special_map = [], bytearray(), self.num_special_tokens, self._id_to_bytes, self._special_id_to_str
        text_ids = self._text_token_ids
        for tid in ids:
            if 0 <= tid < n_spec:
                if not skip_special_tokens or tid in text_ids:
                    if buf:
                        out.append(bytes(buf).decode("utf-8", errors="replace"))
                        buf.clear()
                    out.append(special_map.get(tid, ""))
            elif 0 <= (idx := tid - n_spec) < len(id_to_bytes):
                buf.extend(id_to_bytes[idx])
        if buf:
            out.append(bytes(buf).decode("utf-8", errors="replace"))
        return "".join(out)


def _esc(text: str) -> str:
    return text.translate(_ESCAPE)


def _parts(content) -> list[tuple[str, str]]:
    """A message's content as ("text", escaped text) and ("image", "[IMG]") parts, empty text dropped."""
    out = []
    for item in [content] if isinstance(content, str) else content if isinstance(content, list) else ():
        if isinstance(item, dict) and item.get("type") in ("image_url", "input_image", "image"):
            out.append(("image", "[IMG]"))
        elif text := item if isinstance(item, str) else item.get("text") if isinstance(item, dict) and item.get("type") == "text" else "":
            out.append(("text", _esc(text)))
    return out


def _content_text(content) -> str:
    return "".join(t for _, t in _parts(content))


def _merged(messages: list[dict]) -> list[dict]:
    """Messages as rendered parts, consecutive user (or assistant) messages as one, as mistral_common's normalizer: the
    text of two that meet joined by a blank line; an image or reasoning block between them joins nothing."""
    out: list[dict] = []
    for msg in messages:
        role = "tool" if msg.get("role") == "tool_results" else msg.get("role")
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning")) if role == "assistant" else None
        parts = [("think", f"[THINK]{_esc(reasoning)}[/THINK]")] if reasoning else []
        parts += _parts(msg.get("content"))
        calls = list(msg.get("tool_calls") or []) if role == "assistant" else []
        if out and role in ("user", "assistant") and out[-1]["role"] == role:
            prev = out[-1]
            if parts and prev["parts"] and prev["parts"][-1][0] == parts[0][0] == "text":
                parts[0] = ("text", "\n\n" + parts[0][1])
            prev["parts"] += parts
            prev["calls"] += calls
        else:
            out.append({"role": role, "parts": parts, "calls": calls, "id": msg.get("tool_call_id")})
    return out


def _tool_spec(tool: dict) -> dict:
    """A tool definition as mistral_common writes it: name, description ("" if none) and parameters ({} if none)."""
    fn = tool.get("function", tool) if isinstance(tool, dict) else {}
    return {"type": "function", "function": {"name": fn.get("name", ""), "description": fn.get("description") or "",
                                             "parameters": fn.get("parameters") or {}}}


class MistralChatTemplate:
    """Mistral v15 chat formatter (`[SYSTEM_PROMPT]`, `[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`)."""

    def __init__(self, snap: Path, efforts: tuple[tuple[str, str], ...] = ()):
        path = snap / "tekken.json" if snap.is_dir() else snap
        self.chat_format, self.efforts = "mistral", dict(efforts) or None
        builder = (json.loads(path.read_text(encoding="utf-8")).get("model_settings_builder") or {}) if path.is_file() else {}
        effort = builder.get("reasoning_effort") or {}
        self.has_model_settings = bool(builder)
        self.effort_values, self.effort_default = tuple(effort.get("values") or ()), effort.get("default")
        self.effort_off = THINKING_OFF_EFFORT if THINKING_OFF_EFFORT in self.effort_values else self.effort_default

    def _settings(self, enable_thinking: bool, effort, json_schema) -> str:
        """The [MODEL_SETTINGS] block mistral_common writes once, before the first turn: a level it accepts, always, and
        a response_format's schema."""
        settings = {} if json_schema is None else {"json_schema": json_schema}
        if self.effort_values:
            settings["reasoning_effort"] = (self.effort_off if not enable_thinking else
                                            effort if effort in self.effort_values else self.effort_default)
        if not settings:
            return ""
        return f"[MODEL_SETTINGS]{_esc(json.dumps(settings, ensure_ascii=False))}[/MODEL_SETTINGS]"

    def render(self, messages: list[dict], *, add_generation_prompt: bool = True, enable_thinking: bool = False, tools: list | None = None, **kwargs) -> str:
        parts, idx = ["<s>"], 0
        while idx < len(messages) and isinstance(messages[idx], dict) and messages[idx].get("role") == "system":
            parts.append(f"[SYSTEM_PROMPT]{_content_text(messages[idx].get('content'))}[/SYSTEM_PROMPT]")
            idx += 1
        if tools:
            parts.append(f"[AVAILABLE_TOOLS]{_esc(json.dumps([_tool_spec(t) for t in tools], ensure_ascii=False))}[/AVAILABLE_TOOLS]")
        if self.has_model_settings:
            parts.append(self._settings(enable_thinking, kwargs.get("reasoning_effort"), kwargs.get("json_schema")))

        continue_final, rest = bool(kwargs.get("continue_final_message", False)), _merged(messages[idx:])
        call_ids: list = []  # the calls the next tool results answer, as mistral_common's latest_call_ids
        pos = 0
        while pos < len(rest):
            msg, role = rest[pos], rest[pos]["role"]
            if role == "user":
                p = msg["parts"]
                if len(p) >= 2 and p[-1][0] == "image" and all(k == "text" for k, _ in p[:-1]):
                    p = [p[-1], *p[:-1]]  # mistral_common puts a trailing image first when the rest is text
                parts.append(f"[INST]{''.join(t for _, t in p)}[/INST]")
            elif role == "assistant":
                body = [t for _, t in msg["parts"]]
                for tc in msg["calls"]:
                    fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
                    args = fn.get("arguments", {})
                    body.append(f"[TOOL_CALLS]{_esc(fn.get('name', ''))}[ARGS]{_esc(args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))}")
                    call_ids.append(tc.get("id"))
                parts.append("".join(body))
                if not (pos == len(rest) - 1 and continue_final):
                    parts.append("</s>")
            elif role == "tool":
                end = pos
                while end < len(rest) and rest[end]["role"] == "tool":
                    end += 1
                order, run = {cid: i for i, cid in enumerate(call_ids)}, rest[pos:end]
                # media.prepare lists images in request order: results that carry images in two messages keep it
                if sum(any(k == "image" for k, _ in m["parts"]) for m in run) < 2:
                    run = sorted(run, key=lambda m: order.get(m["id"], math.inf))  # in call order; stable
                for m in run:
                    parts.append(f"[TOOL_RESULTS]{''.join(t for _, t in m['parts'])}[/TOOL_RESULTS]")
                call_ids, pos = [], end
                continue
            pos += 1
        return _RenderedPrompt("".join(parts))
