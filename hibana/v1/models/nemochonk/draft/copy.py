"""Drafts copied from the request's own text: what followed the last earlier occurrence of its latest tokens."""

from __future__ import annotations

KEY = 3  # tokens the index looks up
MIN_MATCH, MAX_MATCH = 6, 64  # tokens that must agree before a copy is worth a round; the most compared
HORIZON = 65536  # tokens an index keeps


class CopyIndex:
    def __init__(self):
        self.tokens: list[int] = []
        self.seen = 0  # the request's tokens read so far; `tokens` drops the oldest
        self.last: dict[tuple[int, ...], int] = {}  # a key -> where its latest occurrence ends

    def read(self, req) -> None:
        """Take in the request's tokens since the last call."""
        prompt, output = req.prompt_ids, req.output_ids
        new = [*prompt[self.seen:], *output[max(0, self.seen - len(prompt)):]]
        self.seen += len(new)
        for token in new:
            # the key before `token`; the latest key stays out until a token follows it, so a lookup never finds itself
            self.last[tuple(self.tokens[-KEY:])] = len(self.tokens)
            self.tokens.append(int(token))
        if len(self.tokens) > 2 * HORIZON:
            self.tokens = self.tokens[-HORIZON:]
            self.last = {tuple(self.tokens[end - KEY:end]): end for end in range(KEY, len(self.tokens))}

    def draft(self, depth: int) -> list[int] | None:
        tokens, n = self.tokens, len(self.tokens)
        at = self.last.get(tuple(tokens[-KEY:])) if n >= 2 * KEY else None
        if at is None or at + depth > n:
            return None
        match = KEY
        while match < min(MAX_MATCH, at) and tokens[at - match - 1] == tokens[n - match - 1]:
            match += 1
        drafts = tokens[at:at + depth]
        # an image's placeholders are negative: they embed nothing
        return drafts if match >= MIN_MATCH and min(drafts) >= 0 else None
