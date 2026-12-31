"""Split Muse Glimmer output into reasoning, content and tool calls, incrementally.

The generation prompt ends with `<|start|>assistant`; the model names each message's recipient and may send several in
a turn:

     to=self<|message|>reasoning<|eom|><|start|>assistant to=commentary<|message|>text<|eom|>
    <|start|>assistant to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eot|>

Messages to self are reasoning; messages to the user and commentary are content. A tool call goes into the content as
the `<tool_call><function=...>` block `parsers/tools.parse_tool_calls` reads (it casts the values by the tool's
schema); a message to a tool that holds no complete call stays in the content as written. The interface is
`parsers/reasoning.ReasoningParser`'s.

The chat endpoints decode these control tokens as `MARKERS`, which is all the parser splits on: "<|eom|>" that the
model writes as text, in ordinary tokens, is content like any other.
"""

from __future__ import annotations

import html
import re

MARKERS = {f"<|{name}|>": f"\x00{name}\x00" for name in ("start", "message", "eom", "eot", "end_of_text")}
START, MESSAGE = MARKERS["<|start|>"], MARKERS["<|message|>"]
INVOKE = re.compile(r'<atem:invoke name="([^"\n]+)">\n?(.*?)</atem:invoke>', re.DOTALL)
PARAMETER = re.compile(r'<atem:parameter name="([^"\n]+)">(.*?)</atem:parameter>', re.DOTALL)


def tool_blocks(body: str) -> str:
    """The calls of one message as `<tool_call>` blocks; the body as it is when it holds none."""
    calls = []
    for name, parameters in INVOKE.findall(body):
        # the template breaks "<|" in text as "< |"; a newline each side is what the tool parser strips
        args = "".join(f"<parameter={html.unescape(k)}>\n{v.replace('< |', '<|')}\n</parameter>\n" for k, v in PARAMETER.findall(parameters))
        calls.append(f"<tool_call>\n<function={html.unescape(name)}>\n{args}</function>\n</tool_call>")
    return "\n".join(calls) or body


class MuseParser:
    def __init__(self, in_reasoning: bool = False, tools: bool = False):
        self.reasoning = ""
        self.content = ""
        self._kind = "header"  # header (before MESSAGE) | self | text | tool | between (after a message's end)
        self._pending = ""  # a possible token start
        self._header = ""
        self._tool = ""
        self._spoke = {"self": False, "text": False}  # a later message of a kind starts a new paragraph

    def _emit(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        if self._kind in self._spoke:
            if self._spoke[self._kind] is None:
                text = "\n\n" + text
            self._spoke[self._kind] = True
            return (text, "") if self._kind == "self" else ("", text)
        if self._kind == "tool":
            self._tool += text
        elif self._kind == "header":
            self._header += text
        return "", ""

    def _flush_tool(self) -> str:
        block = tool_blocks(self._tool) if self._tool.strip() else ""
        self._tool = ""
        return block

    def _token(self, token: str) -> str:
        out = self._flush_tool()
        if token == MESSAGE and self._kind == "header":
            recipient = self._header.partition("to=")[2].strip() or "user"
            self._kind = {"self": "self", "user": "text", "commentary": "text"}.get(recipient, "tool")
            if self._spoke.get(self._kind):
                self._spoke[self._kind] = None
        elif token == START:
            self._kind, self._header = "header", ""
        else:
            self._kind = "between"
        return out

    def feed(self, delta: str) -> tuple[str, str]:
        """Returns (reasoning_delta, content_delta) for this piece of text."""
        text = self._pending + delta
        self._pending = ""
        r_out, c_out = "", ""
        while text:
            at = text.find("\x00")
            if at < 0:
                at = len(text)
            r, c = self._emit(text[:at])
            r_out, c_out, text = r_out + r, c_out + c, text[at:]
            if not text:
                break
            token = next((t for t in MARKERS.values() if text.startswith(t)), None)
            if token is None:
                if any(t.startswith(text) for t in MARKERS.values()):
                    self._pending = text  # an incomplete token: wait for the rest
                    break
                r, c = self._emit(text[:1])
                r_out, c_out, text = r_out + r, c_out + c, text[1:]
                continue
            c_out, text = c_out + self._token(token), text[len(token):]
        self.reasoning += r_out
        self.content += c_out
        return r_out, c_out

    def finish(self) -> tuple[str, str]:
        """Flush at the end of the output: held text, and a tool call the output ended inside."""
        pending, self._pending = self._pending, ""
        r, c = self._emit(pending)
        c += self._flush_tool()
        self.reasoning += r
        self.content += c
        return r, c
