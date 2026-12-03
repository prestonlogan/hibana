"""Split Qwen3 thinking from content, incrementally.

With thinking enabled the template's generation prompt ends with "<think>\\n",
so the model output starts inside the reasoning block and "</think>" closes it.
With thinking disabled the template already closed an empty block, so the
output is plain content. Both cases, and an explicit "<think>" at the start of
the output, are handled.

The close is the real </think> token, not the text: the engine masks that token
inside thinking unless the previous token ends in a newline, so a tag quoted or
explained with ordinary tokens stays inside the reasoning. `feed` takes `marks`,
the character offsets into `delta` where each real close token's "</think>"
starts; only those offsets end the block.

With tools offered, a model can also write its tool call inside a reasoning
block it never closes, and end the turn there (Flash-Next, twice in
308 Claude Code turns). Reasoning from a "<tool_call>" on is held back: a later
real close releases it as reasoning (a call drafted while thinking), and if the
output ends first while it holds a complete call, it becomes content, where
the tool parser finds the call.
"""

from __future__ import annotations

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_START = "<tool_call>"
TOOL_END = "</tool_call>"


class ReasoningParser:
    def __init__(self, in_reasoning: bool, tools: bool = False):
        self.in_reasoning = in_reasoning
        self.tools = tools
        self.reasoning = ""
        self.content = ""
        self._pending = ""  # reasoning or content not emitted yet: a possible tag start, or a held tool call
        self._seen_any = False

    def feed(self, delta: str, marks: tuple[int, ...] = ()) -> tuple[str, str]:
        """Returns (reasoning_delta, content_delta) for this piece of text.
        `marks` are offsets into `delta` where a real </think> token's text
        starts; a "</think>" spelled with other tokens does not close thinking."""
        base = len(self._pending)
        text = self._pending + delta
        self._pending = ""
        marks = [base + m for m in marks]
        r_out, c_out = "", ""
        if not self._seen_any and text:
            self._seen_any = True
            if text.startswith(THINK_START):
                self.in_reasoning = True
                text = text[len(THINK_START):]
                marks = [m - len(THINK_START) for m in marks]
            elif THINK_START.startswith(text):
                self._pending = text
                return "", ""
        while text:
            if self.in_reasoning:
                idx = -1
                for m in marks:
                    if 0 <= m and text.startswith(THINK_END, m):
                        idx = m
                        break
                if idx >= 0:
                    r_out += text[:idx]
                    text = text[idx + len(THINK_END):]
                    self.in_reasoning = False
                    continue
                hold = text.find(TOOL_START) if self.tools else -1
                if hold < 0:
                    hold = len(text) - (_partial_suffix(text, TOOL_START) if self.tools else 0)
                r_out += text[:hold]
                self._pending = text[hold:]
                text = ""
            else:
                c_out += text
                text = ""
        self.reasoning += r_out
        self.content += c_out
        return r_out, c_out

    def finish(self) -> tuple[str, str]:
        """Flush any held-back tail as whichever side we are on; a complete tool call held in reasoning is content."""
        tail, self._pending = self._pending, ""
        if not tail:
            return "", ""
        if self.in_reasoning and not (tail.startswith(TOOL_START) and TOOL_END in tail):
            self.reasoning += tail
            return tail, ""
        self.content += tail
        return "", tail


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest suffix of text that is a proper prefix of tag."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0
