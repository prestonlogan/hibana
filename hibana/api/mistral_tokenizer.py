"""Tekken v15 tokenizer and Mistral v15 chat encoder for NemoChonk-Nano (via mistral-common)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

_IMG_SENTINEL = "\ue001HIBANA_IMG\ue002"
_IMAGE_PART_TYPES = ("image_url", "input_image", "image")


def _mistral_call_id(raw: str | None) -> str:
    s = "".join(ch for ch in (raw or "") if ch.isalnum())
    if len(s) >= 9:
        return s[-9:]
    return (s + uuid.uuid4().hex)[:9]


def _text(content) -> str:
    """A message's text: the string itself, or its text parts joined."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content if isinstance(content, str) else ""


class MistralSnapshotTokenizer:
    """Drop-in replacement for `hibana.tokenizer.SnapshotTokenizer` backed by Tekken v15."""

    def __init__(self, snap: Path):
        self.snap = snap
        self._mt = MistralTokenizer.from_file(str(snap / "tekken.json"))
        self._tok = self._mt.instruct_tokenizer.tokenizer
        self.eos_token_id = 2  # </s>
        self.vocab_size = self._tok.n_words

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, bos=False, eos=False)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids = self.encode(text)
        # Approximate monotonic offsets (used only for prefix boundary detection when render is used)
        n = len(ids)
        if not n:
            return [], []
        step = len(text) / n
        return ids, [(int(i * step), int((i + 1) * step)) for i in range(n)]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        policy = SpecialTokenPolicy.IGNORE if skip_special_tokens else SpecialTokenPolicy.KEEP
        return self._mt.decode(list(ids), special_token_policy=policy)

    def without_specials(self, token_ids: set[int]) -> "MistralSnapshotTokenizer":
        return self


class MistralChatTemplate:
    """Chat encoder for Mistral Tekken v15 (reasoning_effort, tools, multi-turn tool calls, images)."""

    chat_format = "mistral"
    efforts = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}

    def __init__(self, snap: Path):
        self.snap = snap
        self._mt = MistralTokenizer.from_file(str(snap / "tekken.json"))
        self.tool_call_token = self._mt.instruct_tokenizer.tokenizer.get_special_token("[TOOL_CALLS]")

    def _convert_messages(self, messages: list[dict]):
        out = []
        id_map: dict[str, str] = {}
        names: dict[str, str] = {}  # call id -> function name: OpenAI tool messages carry only the id
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content")
            if role in ("system", "developer"):
                out.append(SystemMessage(content=_text(content)))
            elif role == "user":
                if isinstance(content, list):
                    chunks = []
                    for p in content:
                        if not isinstance(p, dict):
                            continue
                        pt = p.get("type")
                        if pt == "text":
                            chunks.append(TextChunk(text=p.get("text", "")))
                        elif pt in _IMAGE_PART_TYPES:
                            chunks.append(TextChunk(text=_IMG_SENTINEL))
                    out.append(UserMessage(content=chunks or ""))
                else:
                    out.append(UserMessage(content=content or ""))
            elif role == "assistant":
                tcs = None
                if m.get("tool_calls"):
                    tcs = []
                    for tc in m["tool_calls"]:
                        orig_id = tc.get("id") or ""
                        mid = id_map.setdefault(orig_id, _mistral_call_id(orig_id))
                        fn = tc.get("function") or {}
                        names[orig_id] = fn.get("name", "")
                        args = fn.get("arguments", "{}")
                        if not isinstance(args, str):
                            args = json.dumps(args, ensure_ascii=False)
                        tcs.append(ToolCall(id=mid, function=FunctionCall(name=fn.get("name", ""), arguments=args)))
                content = _text(content)
                reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                if not (content or reasoning or tcs):
                    continue  # an interrupted turn: the encoder refuses an assistant message with nothing in it
                if reasoning:
                    chunks = [ThinkChunk(thinking=reasoning)]
                    if content:
                        chunks.append(TextChunk(text=content))
                    out.append(AssistantMessage(content=chunks, tool_calls=tcs))
                else:
                    out.append(AssistantMessage(content=content or None, tool_calls=tcs))
            elif role == "tool":
                orig_id = m.get("tool_call_id") or ""
                mid = id_map.get(orig_id) or _mistral_call_id(orig_id)
                parts = content if isinstance(content, list) else []
                plain = isinstance(content, str) or (parts and all(isinstance(p, dict) and p.get("type") == "text" for p in parts))
                text = _text(content) if plain else json.dumps(content, ensure_ascii=False)
                out.append(ToolMessage(name=m.get("name") or names.get(orig_id) or None, tool_call_id=mid, content=text))
        return out

    def _convert_tools(self, tools: list[dict] | None):
        if not tools:
            return None
        out = []
        for t in tools:
            fn = t.get("function", t)
            out.append(Tool(function=Function(
                name=fn.get("name", ""),
                description=fn.get("description", ""),
                parameters=fn.get("parameters") or {"type": "object", "properties": {}},
            )))
        return out

    def encode_chat(
        self,
        messages: list[dict],
        *,
        enable_thinking: bool = True,
        tools: list | None = None,
        reasoning_effort: str | None = None,
        **kwargs,
    ) -> list[int]:
        effort = reasoning_effort if enable_thinking else None
        if enable_thinking and effort is None:
            effort = "high"
        req = ChatCompletionRequest(
            messages=self._convert_messages(messages),
            tools=self._convert_tools(tools),
            reasoning_effort=effort,
        )
        ids = list(self._mt.encode_chat_completion(req).tokens)
        sent = self._mt.instruct_tokenizer.tokenizer.encode(_IMG_SENTINEL, bos=False, eos=False)
        if sent and len(sent) <= len(ids):
            out, i, n = [], 0, len(sent)
            while i < len(ids):
                if ids[i:i + n] == sent:
                    out.append(10)  # [IMG] marker expanded by api/media.py -> [placeholders..., 13]
                    i += n
                else:
                    out.append(ids[i])
                    i += 1
            return out
        return ids

    def render(
        self,
        messages: list[dict],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        tools: list | None = None,
        **kwargs,
    ) -> str:
        ids = self.encode_chat(messages, enable_thinking=enable_thinking, tools=tools,
                               reasoning_effort=kwargs.get("reasoning_effort"))
        return self._mt.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
