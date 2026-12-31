# SPDX-License-Identifier: Apache-2.0
"""Split Mistral v15 output into reasoning (`[THINK]`), content, and tool calls (`[TOOL_CALLS]` / `[ARGS]`), incrementally."""

from __future__ import annotations

import json

THINK_START = "[THINK]"
THINK_END = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"
CALL_ID = "[CALL_ID]"
TOKENS = (
    THINK_START,
    THINK_END,
    TOOL_CALLS,
    ARGS,
    CALL_ID,
)


def _tool_block(name: str, args_json: str) -> str | None:
    """Format a validated `(name, args_json)` tool call as `<tool_call>` JSON for `parsers/tools.parse_tool_calls`."""
    name = name.strip()
    if not name:
        return None
    try:
        args = json.loads(args_json)
    except (ValueError, TypeError):
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


class MistralParser:
    """Incremental parser for Mistral `[THINK]`/`[/THINK]` reasoning and `[TOOL_CALLS]name[ARGS]{...}` tool calls."""

    def __init__(self, in_reasoning: bool = False, tools: bool = False):
        self.tools = tools
        self.reasoning = ""
        self.content = ""
        self._state = "reasoning" if in_reasoning else "content"
        self._pending = ""
        self._tool_name = ""
        self._tool_args: list[str] = []  # pieces, joined when the call ends: `+=` on an attribute copies the string
        self._tool_raw: list[str] = []
        self._json_started = False
        self._json_depth = 0
        self._json_in_str = False
        self._json_escape = False
        self._array_depth = 0

    def _reset_tool(self) -> None:
        self._tool_name = ""
        self._tool_args = []
        self._tool_raw = []
        self._json_started = False
        self._json_depth = 0
        self._json_in_str = False
        self._json_escape = False
        self._array_depth = 0

    def _flush_tool(self) -> str:
        raw, text = "".join(self._tool_raw), "".join(self._tool_args).strip()
        if self._state == "tool_array":
            blocks: list[str] = []
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict):
                            name = item.get("name", "")
                            args = item.get("arguments", {})
                            args_s = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                            b = _tool_block(name, args_s)
                            if b is not None:
                                blocks.append(b)
            except (ValueError, TypeError):
                pass
            out = "".join(blocks) if blocks else raw
            self._reset_tool()
            self._state = "content"
            return out

        if self._state in ("tool_name", "tool_call_id", "tool_args"):
            block = _tool_block(self._tool_name, text) if text else None
            out = block if block is not None else raw
            self._reset_tool()
            self._state = "content"
            return out
        return ""

    def _advance_json(self, ch: str, open_ch: str, close_ch: str, depth: int) -> int:
        if self._json_escape:
            self._json_escape = False
        elif self._json_in_str:
            if ch == "\\":
                self._json_escape = True
            elif ch == '"':
                self._json_in_str = False
        else:
            if ch == '"':
                self._json_in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
        return depth

    def _emit_plain(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        if self._state == "reasoning":
            return chunk, ""
        if self._state == "content":
            return "", chunk

        c_out = ""
        idx = 0
        while idx < len(chunk):
            if self._state == "tool_name":
                ch = chunk[idx]
                self._tool_raw.append(ch)
                if ch == "{" and self._tool_name.strip():
                    self._state = "tool_args"
                    self._tool_args = ["{"]
                    self._json_started = True
                    self._json_depth = 1
                    idx += 1
                    continue
                if ch == "[" and not self._tool_name.strip():
                    self._state = "tool_array"
                    self._tool_args = ["["]
                    self._array_depth = 1
                    idx += 1
                    continue
                self._tool_name += ch
                idx += 1
            elif self._state == "tool_call_id":
                ch = chunk[idx]
                self._tool_raw.append(ch)
                if ch == "{":
                    self._state = "tool_args"
                    self._tool_args = ["{"]
                    self._json_started = True
                    self._json_depth = 1
                idx += 1
            elif self._state == "tool_args":
                ch = chunk[idx]
                self._tool_raw.append(ch)
                self._tool_args.append(ch)
                idx += 1
                if not self._json_started:
                    if ch in " \t\r\n":
                        continue
                    if ch == "{":
                        self._json_started = True
                        self._json_depth = 1
                    else:
                        # Non-object garbage after [ARGS]: let finish() fall back to raw.
                        self._json_started = True
                        self._json_depth = -1
                    continue
                if self._json_depth < 0:
                    continue
                self._json_depth = self._advance_json(ch, "{", "}", self._json_depth)
                if self._json_depth == 0:
                    c_out += self._flush_tool()
                    if idx < len(chunk):
                        r_rest, c_rest = self._emit_plain(chunk[idx:])
                        return r_rest, c_out + c_rest
                    break
            elif self._state == "tool_array":
                ch = chunk[idx]
                self._tool_raw.append(ch)
                self._tool_args.append(ch)
                idx += 1
                self._array_depth = self._advance_json(ch, "[", "]", self._array_depth)
                if self._array_depth == 0:
                    c_out += self._flush_tool()
                    if idx < len(chunk):
                        r_rest, c_rest = self._emit_plain(chunk[idx:])
                        return r_rest, c_out + c_rest
                    break
        return "", c_out

    def _on_token(self, token: str) -> tuple[str, str]:
        if token == THINK_START:
            if self._state in ("tool_name", "tool_call_id", "tool_args", "tool_array"):
                c = self._flush_tool()
                self._state = "reasoning"
                return "", c
            self._state = "reasoning"
            return "", ""
        if token == THINK_END:
            if self._state == "reasoning":
                self._state = "content"
            return "", ""
        if token == TOOL_CALLS:
            if not self.tools:
                if self._state == "reasoning":
                    self._state = "content"
                return "", TOOL_CALLS
            c = self._flush_tool()
            self._state = "tool_name"
            self._tool_raw = [TOOL_CALLS]
            return "", c
        if token == CALL_ID:
            if self._state == "tool_name":
                self._tool_raw.append(CALL_ID)
                self._state = "tool_call_id"
                return "", ""
            if self._state in ("tool_call_id", "tool_args", "tool_array"):
                self._tool_raw.append(CALL_ID)
                return "", ""
            return self._emit_plain(CALL_ID) if self._state in ("reasoning", "content") else ("", "")
        if token == ARGS:
            if self._state in ("tool_name", "tool_call_id"):
                self._tool_raw.append(ARGS)
                self._state = "tool_args"
                return "", ""
            return self._emit_plain(ARGS)
        return "", ""

    def feed(self, delta: str) -> tuple[str, str]:
        """Consume `delta` and return `(reasoning_delta, content_delta)`."""
        text = self._pending + delta
        self._pending = ""
        r_out, c_out = "", ""
        i, n = 0, len(text)  # walked by index: re-slicing the rest per piece is quadratic in a large tool argument
        while i < n:
            if self._state in ("tool_args", "tool_array") and self._json_in_str:
                at = text.find('"', i) + 1 or n
            else:
                at = text.find("[", i)
                at = n if at < 0 else at
            if at > i:
                r, c = self._emit_plain(text[i:at])
                r_out, c_out = r_out + r, c_out + c
                i = at
                continue

            token = next((t for t in TOKENS if text.startswith(t, i)), None)
            if token is not None:
                r, c = self._on_token(token)
                r_out, c_out = r_out + r, c_out + c
                i += len(token)
                continue

            rest = text[i : i + len(TOOL_CALLS)]  # the longest token: a longer rest is no token's prefix
            if len(rest) == n - i and any(t.startswith(rest) for t in TOKENS):
                self._pending = rest
                break

            r, c = self._emit_plain(text[i])
            r_out, c_out = r_out + r, c_out + c
            i += 1

        self.reasoning += r_out
        self.content += c_out
        return r_out, c_out

    def finish(self) -> tuple[str, str]:
        """Flush any held partial token or unfinished tool call at end of generation."""
        pending, self._pending = self._pending, ""
        r, c = self._emit_plain(pending)
        c += self._flush_tool()
        self.reasoning += r
        self.content += c
        return r, c
