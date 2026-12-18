"""Incremental parser for Mistral Tekken v15 output: [THINK]...[/THINK] reasoning and [TOOL_CALLS] calls.

Tool calls emitted by NemoChonk-Nano look like:
  [TOOL_CALLS]func_name[CALL_ID]abc123456[ARGS]{"city": "Tokyo"}
or without [CALL_ID]:
  [TOOL_CALLS]func_name[ARGS]{"city": "Tokyo"}

Each completed tool call is emitted into `self.content` as a `<tool_call>` JSON block
(`{"name": ..., "arguments": ..., "id": ...}`), which `hibana.api.parsers.tools.parse_tool_calls`
reads identically for streaming and non-streaming chat endpoints.
"""

from __future__ import annotations

import json

THINK_START = "[THINK]"
THINK_END = "[/THINK]"
TOOL_START = "[TOOL_CALLS]"
CALL_ID = "[CALL_ID]"
ARGS_TAG = "[ARGS]"
EOS_TAG = "</s>"
_SPECIALS = (THINK_START, THINK_END, TOOL_START, CALL_ID, ARGS_TAG, EOS_TAG)


def _format_tool_block(name: str, args_text: str, call_id: str = "") -> str:
    name = name.strip()
    args_text = args_text.strip()
    if not name:
        return args_text
    try:
        args = json.loads(args_text) if args_text else {}
        if not isinstance(args, dict):
            return f"{TOOL_START}{name}{ARGS_TAG}{args_text}"
    except ValueError:
        return f"{TOOL_START}{name}{ARGS_TAG}{args_text}"
    payload = {"name": name, "arguments": args}
    if call_id.strip():
        payload["id"] = call_id.strip()
    return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"


def _partial_prefix(text: str) -> int:
    for n in range(min(max(len(t) for t in _SPECIALS) - 1, len(text)), 0, -1):
        suffix = text[-n:]
        if any(t.startswith(suffix) for t in _SPECIALS):
            return n
    return 0


class MistralParser:
    def __init__(self, in_reasoning: bool = False, tools: bool = False):
        self.reasoning = ""
        self.content = ""
        self.tools = tools
        self._state = "thinking" if in_reasoning else "text"  # thinking | text | tool_name | tool_id | tool_args | done
        self._pending = ""
        self._t_name = ""
        self._t_id = ""
        self._t_args = ""

    def _flush_tool(self) -> str:
        if self._state not in ("tool_name", "tool_id", "tool_args"):
            return ""
        out = _format_tool_block(self._t_name, self._t_args, self._t_id) if self._t_name.strip() else ""
        self._t_name = self._t_id = self._t_args = ""
        return out

    def _emit_plain(self, s: str) -> tuple[str, str]:
        if not s or self._state == "done":
            return "", ""
        if self._state == "thinking":
            return s, ""
        if self._state == "text":
            return "", s
        if self._state == "tool_name":
            self._t_name += s
        elif self._state == "tool_id":
            self._t_id += s
        elif self._state == "tool_args":
            self._t_args += s
        return "", ""

    def feed(self, delta: str) -> tuple[str, str]:
        text = self._pending + delta
        self._pending = ""
        r_out, c_out = "", ""
        while text:
            # Find earliest possible special marker ("[" or "<")
            pos_b = text.find("[")
            pos_l = text.find("<")
            candidates = [p for p in (pos_b, pos_l) if p >= 0]
            if not candidates:
                r, c = self._emit_plain(text)
                r_out += r
                c_out += c
                break
            at = min(candidates)
            if at > 0:
                r, c = self._emit_plain(text[:at])
                r_out += r
                c_out += c
                text = text[at:]
            matched = next((t for t in _SPECIALS if text.startswith(t)), None)
            if matched is None:
                if any(t.startswith(text) for t in _SPECIALS):
                    self._pending = text
                    break
                r, c = self._emit_plain(text[0])
                r_out += r
                c_out += c
                text = text[1:]
                continue
            text = text[len(matched):]
            if matched == EOS_TAG:
                c_out += self._flush_tool()
                self._state = "done"
                break
            elif matched == THINK_START:
                c_out += self._flush_tool()
                self._state = "thinking"
            elif matched == THINK_END:
                if self._state == "thinking":
                    self._state = "text"
            elif matched == TOOL_START:
                c_out += self._flush_tool()
                self._state = "tool_name"
            elif matched == CALL_ID and self._state in ("tool_name", "tool_id"):
                self._state = "tool_id"
            elif matched == ARGS_TAG and self._state in ("tool_name", "tool_id"):
                self._state = "tool_args"
            else:
                r, c = self._emit_plain(matched)
                r_out += r
                c_out += c
        self.reasoning += r_out
        self.content += c_out
        return r_out, c_out

    def finish(self) -> tuple[str, str]:
        tail, self._pending = self._pending, ""
        r, c = self._emit_plain(tail)
        c += self._flush_tool()
        self.reasoning += r
        self.content += c
        return r, c
