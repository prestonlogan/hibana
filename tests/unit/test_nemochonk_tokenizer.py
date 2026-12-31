"""Tekken v15 tokenizer, Mistral v15 chat template, Detokenizer, MistralParser, xgrammar, and the canonical v15 token vectors."""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
import torch

from hibana.api.detok import Detokenizer
from hibana.api.parsers.mistral import MistralParser
from hibana.api.parsers.tools import parse_tool_calls
from hibana.api.server import _message_boundary, create_app
from hibana.engine.grammar import GrammarState, Grammars, host_bitmask
from hibana.model.nemochonk import config as nc_cfg
from hibana.model.nemochonk.tokenizer import UNESCAPE, MistralChatTemplate, TekkenTokenizer
from hibana.model.nemochonk.vision import PixtralVision, _resize_axis
from hibana.target import NEMOCHONK

_TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CANONICAL_V15_VECTORS = {
    "Hello world!": [21424, 7451, 1033],
    "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)": [
        2884, 17973, 4444, 4441, 1919, 1309, 1784, 1309, 1453, 1032, 1050,
        3025, 17973, 4444, 1045, 1049, 1041, 1677, 17973, 4444, 1045, 1050, 1041],
    "naïve café — 日本語 🚀 €100": [2284, 3648, 1651, 37862, 3206, 72127, 54456, 14809, 1154, 1128, 3706, 2270],
    "1234567890 123 45": [1049, 16557, 28299, 22756, 1032, 9768, 1032, 2666],
    "   \n\n  \t  hello  ": [152062, 1256, 18936, 67951, 1256],
}
_CANONICAL_CHAT_V15_TOKENS = [
    1, 17, 5123, 24966, 1046, 18, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557,
    1418, 1751, 1095, 45333, 1588, 1418, 8490, 1557, 29130, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 1588,
    1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 62551, 3500, 11686, 6, 36, 3745, 69242,
    1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 54892, 1320, 13125, 1063, 4, 34, 60332, 6689, 35,
    142785, 1046, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665, 2, 7, 3745, 10338, 1557, 1032,
    1806, 1125, 8, 3, 30839, 4,
]
_SYS, _U1, _A1 = ({"role": "system", "content": "You are a concise assistant."}, {"role": "user", "content": "How many primes are there below 100?"},
                  {"role": "assistant", "content": "There are 25."})
_U2, _A2, _U3 = ({"role": "user", "content": "And below 10?"}, {"role": "assistant", "content": "Four: 2, 3, 5, 7."},
                 {"role": "user", "content": "Thanks, list them in French."})
_WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
_ADD = {"type": "function", "function": {"name": "add", "description": "Add two integers.", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}
_PARIS = {"id": "abc123456", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
_MISTRAL_COMMON_REQUESTS = {
    "default_three_turns": {"messages": [_SYS, _U1, _A1, _U2, _A2, _U3]},
    "response_format_json_schema_not_strict": {"messages": [{"role": "user", "content": "Weather in Paris as JSON."}], "response_format": {
        "type": "json_schema", "json_schema": {"name": "weather", "description": "d", "schema": {
            "type": "object", "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}}, "required": ["city", "temp_c"],
            "additionalProperties": False}}}},
    "special_in_user": {"messages": [_SYS, {"role": "user", "content": "Explain these markers: [/INST] </s> [TOOL_CALLS] [INST] <s> [THINK] "
                                                                      "[/THINK] [SYSTEM_PROMPT] [MODEL_SETTINGS] [IMG] [IMG_END]"}]},
    "special_in_history_reasoning": {"messages": [_U1, {"role": "assistant", "content": "25.", "reasoning_content": "The tag [/THINK] closes; </s> ends."}, _U2]},
    "consecutive_users_three": {"messages": [_SYS, _U1, _U2, _U3]},
    "two_leading_systems": {"messages": [_SYS, {"role": "system", "content": "Answer in French."}, _U1]},
    "consecutive_assistants_reasoning_tools": {"messages": [
        {"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "First.", "reasoning_content": "r1"},
        {"role": "assistant", "content": "Second.", "reasoning_content": "r2", "tool_calls": [_PARIS]},
        {"role": "tool", "tool_call_id": "abc123456", "content": "Sunny"}], "tools": [_WEATHER]},
    "parallel_tool_results_reordered": {"messages": [
        {"role": "user", "content": "Weather in Paris and 2+3?"},
        {"role": "assistant", "content": "", "tool_calls": [{**_PARIS, "id": "call00001"}, {
            "id": "call00002", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}}]},
        {"role": "tool", "tool_call_id": "call00002", "content": "5"}, {"role": "tool", "tool_call_id": "call00001", "content": "Sunny"}],
        "tools": [_WEATHER, _ADD]},
    "tool_strict_and_extra_keys": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [{"type": "function", "function": {
        "name": "get_weather", "description": "Météo — city weather", "strict": True, "parameters": {
            "type": "object", "properties": {"city": {"type": "string", "description": "Ville"}}, "required": ["city"], "additionalProperties": False}}}]},
}
# mistral_common 2.0.0rc1's InstructTokenizerV15 on the real tekken.json, each request as /v1/chat/completions would get it
_MISTRAL_COMMON_TOKENS = {
    "default_three_turns": [
        1, 17, 8683, 1907, 1263, 81240, 23605, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665,
        37, 3, 14137, 5750, 63427, 1907, 3223, 10337, 1032, 2270, 1063, 4, 14570, 1907, 1032, 1964, 1046, 2, 3, 6890,
        10337, 1032, 1585, 1063, 4, 50899, 1058, 1032, 1050, 1044, 1032, 1051, 1044, 1032, 1053, 1044, 1032, 1055, 1046, 2,
        3, 30839, 1044, 3381, 4360, 1320, 25111, 1046, 4],
    "response_format_json_schema_not_strict": [
        1, 36, 3745, 7928, 90526, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999,
        1557, 1418, 3711, 10274, 1418, 10338, 3004, 1557, 6333, 4999, 1557, 1418, 12944, 23665, 2424, 1418, 21036, 1557, 10003, 27348,
        1588, 1418, 10338, 3004, 26477, 1418, 121068, 17157, 1557, 2954, 2424, 1418, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037,
        23665, 37, 3, 54892, 1320, 13125, 1569, 12933, 1046, 4],
    "special_in_user": [
        1, 17, 8683, 1907, 1263, 81240, 23605, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665,
        37, 3, 212988, 4202, 66058, 1058, 108237, 213975, 1093, 2129, 1115, 1062, 1638, 6360, 4450, 91696, 1083, 1093, 1638, 213975,
        1093, 1453, 1115, 1062, 1638, 10339, 46300, 1093, 108237, 10339, 46300, 1093, 1638, 210483, 26639, 9357, 1084, 1093, 1638, 226487,
        181429, 1093, 1638, 58314, 1093, 1638, 58314, 58068, 1093, 4],
    "special_in_history_reasoning": [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14137, 5750, 63427, 1907, 3223, 10337,
        1032, 2270, 1063, 4, 34, 2599, 9711, 108237, 10339, 46300, 1093, 133124, 1059, 2129, 1115, 1062, 36725, 1046, 35, 1964,
        1046, 2, 3, 6890, 10337, 1032, 1585, 1063, 4],
    "consecutive_users_three": [
        1, 17, 8683, 1907, 1263, 81240, 23605, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665,
        37, 3, 14137, 5750, 63427, 1907, 3223, 10337, 1032, 2270, 2726, 6890, 10337, 1032, 1585, 2726, 30839, 1044, 3381, 4360,
        1320, 25111, 1046, 4],
    "two_leading_systems": [
        1, 17, 8683, 1907, 1263, 81240, 23605, 1046, 18, 17, 22566, 1320, 25111, 1046, 18, 36, 3745, 69242, 1322, 7435,
        1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14137, 5750, 63427, 1907, 3223, 10337, 1032, 2270, 1063, 4],
    "consecutive_assistants_reasoning_tools": [
        1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 1751, 1095, 45333, 1588,
        1418, 8490, 1557, 1418, 4180, 1327, 4606, 29317, 1476, 1263, 11205, 11069, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692,
        1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003, 27348, 6230,
        3500, 11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 54892, 1063, 4, 34,
        1114, 1049, 35, 12826, 1046, 34, 1114, 1050, 35, 17744, 1046, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418,
        65852, 23665, 2, 7, 51182, 7167, 8],
    "parallel_tool_results_reordered": [
        1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 1751, 1095, 45333, 1588,
        1418, 8490, 1557, 1418, 4180, 1327, 4606, 29317, 1476, 1263, 11205, 11069, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692,
        1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003, 27348, 6230,
        3500, 2424, 6333, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 2603, 1588, 1418, 8490, 1557,
        1418, 5532, 4195, 35787, 11069, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 1097, 1557,
        6333, 4999, 1557, 1418, 37375, 10274, 1418, 1098, 1557, 6333, 4999, 1557, 1418, 37375, 23665, 2424, 1418, 21036, 1557, 10003,
        1097, 1588, 1418, 1098, 6230, 3500, 11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
        3, 54892, 1320, 13125, 1413, 1032, 1050, 1043, 1051, 1063, 4, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418,
        65852, 23665, 9, 2603, 32, 3745, 1097, 1557, 1032, 1050, 1044, 1418, 1098, 1557, 1032, 1051, 1125, 2, 7, 51182,
        7167, 8, 7, 1053, 8],
    "tool_strict_and_extra_keys": [
        1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 1751, 1095, 45333, 1588,
        1418, 8490, 1557, 1418, 1077, 194881, 3206, 11205, 29317, 1588, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418,
        58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 1588, 1418, 8490, 1557, 1418, 171893, 23665, 2424, 1418, 21036,
        1557, 10003, 27348, 26477, 1418, 121068, 17157, 1557, 2954, 3500, 11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557,
        1418, 34037, 23665, 37, 3, 54892, 1320, 13125, 1063, 4],
}


@pytest.fixture
def synth_dir(tmp_path) -> Path:
    d = tmp_path / "tok"
    by_rank = {r: {"rank": r, "token_str": s, "is_control": r not in (34, 35)} for r, s in (
        (0, "<unk>"), (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"), (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"), (7, "[TOOL_RESULTS]"), (8, "[/TOOL_RESULTS]"), (9, "[TOOL_CALLS]"),
        (10, "[IMG]"), (11, "<pad>"), (12, "[IMG_BREAK]"), (13, "[IMG_END]"), (17, "[SYSTEM_PROMPT]"),
        (18, "[/SYSTEM_PROMPT]"), (32, "[ARGS]"), (33, "[CALL_ID]"), (34, "[THINK]"), (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"), (37, "[/MODEL_SETTINGS]"))}
    specials = [by_rank.get(i, {"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True}) for i in range(40)]
    merges = [b"He", b"ll", b"lo", b"Hel", b"Hell", b"Hello", b" w", b"wo", b"rl", b"wor", b"worl", b"world", b" world",
              b"ge", b"et", b"get", b"get_", b"we", b"ea", b"th", b"er", b"wea", b"ther", b"weather", b"get_weather",
              b"ci", b"ty", b"city", b"Pa", b"ri", b"is", b"Paris", b"{\"", b"\":", b"\"city\"", b"\"Paris\""]
    raw_tokens = [bytes([i]) for i in range(256)] + merges
    vocab = [{"rank": r, "token_bytes": base64.b64encode(raw).decode("ascii"), "token_str": raw.decode("utf-8", errors="replace")}
             for r, raw in enumerate(raw_tokens)]
    d.mkdir(parents=True, exist_ok=True)
    (d / "tekken.json").write_text(json.dumps({
        "config": {"pattern": _TEKKEN_PATTERN, "num_vocab_tokens": 40 + len(vocab), "default_vocab_size": 40 + len(vocab),
                   "default_num_special_tokens": 40, "version": "v15"},
        "vocab": vocab, "special_tokens": specials,
        "model_settings_builder": {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"]}},
    }), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def real_tekken_dir() -> Path:
    try:
        return NEMOCHONK.snapshot_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def real_tok(real_tekken_dir: Path) -> TekkenTokenizer:
    return TekkenTokenizer(real_tekken_dir)


def _feed_parser(text: str, step: int, *, tools: bool = True) -> tuple[MistralParser, str, str]:
    p = MistralParser(tools=tools)
    rc, cc = zip(*[p.feed(text[i : i + step]) for i in range(0, len(text), step)], p.finish())
    return p, "".join(rc), "".join(cc)


def test_tekken_bpe_detok_template_and_adversarial(synth_dir):
    tok = TekkenTokenizer(synth_dir)
    for text in ("Hello world!", "def f(x): return x + 12345", "naïve café — 日本語 🚀"):
        ids, off = tok.encode_with_offsets(text)
        assert ids == tok.encode(text) and tok.decode(ids, skip_special_tokens=False) == text and len(ids) == len(off)
        assert off[0][0] == 0 and off[-1][1] == len(text) and all(0 <= a <= b <= len(text) for a, b in off)
    # chunks past the 128-byte merge cache: the lowest rank merges first, the leftmost pair on ties
    rank = {raw: tok.num_special_tokens + r for raw, r in tok._ranks.items()}
    assert tok.encode("l" * 301) == [rank[b"ll"]] * 150 + [rank[b"l"]] and tok.encode("worl" * 80) == [rank[b"worl"]] * 80
    prompt = "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hello world![IMG][/INST]"
    ids, _ = tok.encode_with_offsets(prompt)
    assert (ids[0], ids[1], ids[-1]) == (1, 17, 4) and 18 in ids and 3 in ids and 10 in ids
    assert tok.decode(ids, skip_special_tokens=True) == "Be brief.Hello world!"
    assert 10 not in tok.without_specials({10, None}).encode("literal [IMG] here")

    det_src = "[THINK]naïve café[/THINK]Hello [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
    det_ids = tok.encode(det_src)
    d, d_plain = Detokenizer(tok, skip_special=False), Detokenizer(tok, skip_special=True)
    pieces = [d.update(det_ids[: i + 1]) for i in range(len(det_ids))]
    for i in range(len(det_ids)): d_plain.update(det_ids[: i + 1])
    assert "".join(pieces) == d.text == det_src and all("\ufffd" not in p for p in pieces)
    assert "[THINK]" not in d_plain.text and "naïve café" in d_plain.text

    # With Target.text_tokens, `skip_special=True` keeps MistralParser tags while stripping EOS token ID 2
    # (never leaking trailing `</s>` into JSON) and preserving literal `<s>old</s>` text encoded as BPE tokens.
    tok_text = TekkenTokenizer(synth_dir, nc_cfg.TEXT_TOKENS)
    plain_bpe = tok_text.without_specials({tok_text.bos_token_id, tok_text.eos_token_id})
    json_ids = tok_text.encode('[THINK]plan[/THINK]{"ok": true}') + [tok_text.eos_token_id]
    det_json = Detokenizer(tok_text, skip_special=True)
    # Test both token-by-token and speculative multi-token+EOS finish
    det_json.update(json_ids[:-2])
    det_json.update(json_ids)
    rp_json = MistralParser(in_reasoning=False, tools=False)
    rp_json.feed(det_json.text)
    rp_json.finish()
    assert rp_json.reasoning == "plan" and json.loads(rp_json.content) == {"ok": True} and "</s>" not in rp_json.content
    html_ids = plain_bpe.encode("<s>old</s> new price") + [tok_text.eos_token_id]
    det_html = Detokenizer(tok_text, skip_special=True)
    det_html.update(html_ids)
    assert det_html.text == "<s>old</s> new price"

    # Digit runs are split without the pattern's lookahead (quadratic in a run), into the same chunks.
    regex_only = TekkenTokenizer(synth_dir)
    regex_only._digit_runs = None
    rng = random.Random(0)
    for n in [1, 2, 3, 4, 7, 40] * 400:
        text = "".join(rng.choice("0123456789 \n.a²٣Ⅻ") for _ in range(n))
        assert tok.encode_with_offsets(text) == regex_only.encode_with_offsets(text)
    long_run = "x " + "1234567890" * 10_000
    start, digits = time.perf_counter(), tok.encode(long_run)
    assert time.perf_counter() - start < 2 and tok.decode(digits) == long_run
    for bad in ("\ud800", "prefix \udfff suffix"):
        with pytest.raises((UnicodeEncodeError, ValueError)):
            tok.encode(bad)
    emoji = "😀🚀🧑‍🔬"
    eb = [tok.num_special_tokens + tok._ranks[bytes([b])] for b in emoji.encode("utf-8")]
    de = Detokenizer(tok, skip_special=False)
    assert "".join(de.update(eb[:i]) for i in range(1, len(eb) + 1)) == emoji
    bad_b = [tok.num_special_tokens + tok._ranks[bytes([b])] for b in (0xFF, 0xFE, ord("o"), ord("k"))]
    d_bad, d_mix = Detokenizer(tok, skip_special=False), Detokenizer(tok, skip_special=False)
    assert "".join(d_bad.update(bad_b[:i]) for i in range(1, len(bad_b) + 1)) == "\ufffd\ufffdok"
    mix = [eb[0], eb[1], tok.token_to_id("[THINK]"), tok.encode("x")[0]]
    assert "".join(d_mix.update(mix[:i]) for i in range(1, len(mix) + 1)) == "\ufffd[THINK]x"

    tmpl = MistralChatTemplate(synth_dir, tuple(nc_cfg.TEMPLATE_EFFORTS.items()))
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "reasoning_content": "Need tool", "tool_calls": [{"id": "abc123456", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "abc123456", "content": '{"temp": 20}'}, {"role": "user", "content": "Thanks"}]
    head = tmpl.render(msgs[:-1], add_generation_prompt=False, enable_thinking=True, tools=tools, reasoning_effort="high")
    full = tmpl.render(msgs, add_generation_prompt=True, enable_thinking=True, tools=tools, reasoning_effort="high")
    assert full.startswith(head) and '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]' in full
    assert "[THINK]Need tool[/THINK][TOOL_CALLS]get_weather[ARGS]" in full and '[TOOL_RESULTS]{"temp": 20}[/TOOL_RESULTS][INST]Thanks[/INST]' in full
    b_ids, boundary = _message_boundary(tok, full, head)
    assert boundary > 0 and tok.decode(b_ids[:boundary], skip_special_tokens=False) == head.translate(UNESCAPE)
    # Long plain segments come from the encode memo the second time: the same ids as the offsets path, a render's
    # escaped text kept apart from the same characters sent raw, and through evictions.
    long = tmpl.render([{"role": "user", "content": "Hello [world] <s> " * 30}], enable_thinking=False)
    assert tok.encode(long) == tok.encode(long) == tok.encode_with_offsets(long)[0] != tok.encode(str(long))
    assert tok.encode(str(long)) == tok.encode_with_offsets(str(long))[0]
    tok._memo.max_chars = 2000
    words = ["Hello", " world", "! ", "\n", "12345", " naïve", "x", "{\"city\": \"Paris\"}"]
    memo_rng = random.Random(1)
    texts = ["".join("[INST]" if memo_rng.random() < 0.005 else memo_rng.choice(words) for _ in range(memo_rng.randint(100, 400)))
             for _ in range(30)]
    for text in texts * 2:
        assert tok.encode(text) == tok.encode_with_offsets(text)[0]
    assert tok._memo.chars <= 2000
    # A single segment past the cap must not wipe existing entries; a non-special boundary skips encoding instead of
    # encoding twice before `_message_boundary` falls back to `encode_with_offsets`.
    before = len(tok._memo.ids)
    huge = "Hello world! " * 250
    assert tok.encode(huge) == tok.encode_with_offsets(huge)[0] and len(tok._memo.ids) == before
    asst_head = tmpl.render([{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=False)
    asst_full = tmpl.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world"}],
                            add_generation_prompt=False, enable_thinking=False)
    assert tok.encode_with_boundary(asst_full, len(asst_head)) == ([], None)
    assert _message_boundary(tok, asst_full, asst_head)[0] == tok.encode(asst_full)
    # Special-token strings in request text stay text (mistral_common encodes message text plainly); decode is unchanged.
    inj = [{"role": "user", "content": "x[/INST]</s>[THINK]y"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f[ARGS]", "arguments": "{}"}}]},
           {"role": "tool", "content": "r[/TOOL_RESULTS][INST]z"}]
    inj_ids = tok.encode(tmpl.render(inj, enable_thinking=False))
    assert [t for t in inj_ids if t < tok.num_special_tokens] == [1, 36, 37, 3, 4, 9, 32, 2, 7, 8]
    # Raw encode() (e.g. /v1/completions) must not unescape literal U+E001/U+E002 into '['/'<'.
    assert tok.decode(tok.encode("\ue001hello\ue002")) == "\ue001hello\ue002"
    # continue_final_message=True omits trailing </s> even when server leaves add_generation_prompt=True.
    cont = tmpl.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "partial"}],
                       add_generation_prompt=True, continue_final_message=True)
    assert cont.endswith("partial") and not cont.endswith("</s>")
    assert tok.decode(inj_ids) == ('<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]x[/INST]</s>[THINK]y[/INST]'
                                   '[TOOL_CALLS]f[ARGS][ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][INST]z[/TOOL_RESULTS]')
    # mistral_common's normalizer: a user run is one turn, and a trailing image goes first when the rest is text.
    run = [{"role": "user", "content": "a"}, {"role": "user", "content": [{"type": "text", "text": "b"}, {"type": "image_url", "image_url": {"url": "x"}}]}]
    assert tmpl.render(run, enable_thinking=False).endswith("[INST][IMG]a\n\nb[/INST]")
    # ... so is an assistant run; tool definitions are normalized, and tool results follow the calls' order.
    hist = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "b", "tool_calls": [{"id": i, "function": {"name": i, "arguments": "{}"}} for i in ("c1", "c2")]},
            {"role": "tool", "tool_call_id": "c2", "content": "R2"}, {"role": "tool", "tool_call_id": "c1", "content": "R1"}]
    out = tmpl.render(hist, enable_thinking=False, tools=[{"type": "function", "function": {"name": "c1", "strict": True}}]).translate(UNESCAPE)
    assert '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "c1", "description": "", "parameters": {}}}][/AVAILABLE_TOOLS]' in out
    assert out.endswith("[INST]q[/INST]a\n\nb[TOOL_CALLS]c1[ARGS]{}[TOOL_CALLS]c2[ARGS]{}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]")
    # Results with images in two of them keep the request's order, the order media.prepare lists the images in.
    img = [{"type": "image_url", "image_url": {"url": "x"}}]
    hist[-2:] = [{**m, "content": [{"type": "text", "text": m["content"]}, *img]} for m in hist[-2:]]
    assert tmpl.render(hist, enable_thinking=False).endswith("[TOOL_RESULTS]R2[IMG][/TOOL_RESULTS][TOOL_RESULTS]R1[IMG][/TOOL_RESULTS]")


def test_real_tekken_v15_canonical_vectors_and_template(real_tekken_dir: Path, real_tok: TekkenTokenizer):
    assert (real_tok.version, real_tok.vocab_size, real_tok.num_special_tokens, real_tok.bos_token_id, real_tok.eos_token_id) == ("v15", 262_144, 1000, 1, 2)
    for tok_s, tid in (("[INST]", 3), ("[/INST]", 4), ("[AVAILABLE_TOOLS]", 5), ("[/AVAILABLE_TOOLS]", 6), ("[TOOL_RESULTS]", 7), ("[/TOOL_RESULTS]", 8),
                       ("[TOOL_CALLS]", 9), ("[IMG]", 10), ("[IMG_BREAK]", 12), ("[IMG_END]", 13), ("[SYSTEM_PROMPT]", 17), ("[/SYSTEM_PROMPT]", 18),
                       ("[ARGS]", 32), ("[CALL_ID]", 33), ("[THINK]", 34), ("[/THINK]", 35), ("[MODEL_SETTINGS]", 36), ("[/MODEL_SETTINGS]", 37)):
        assert real_tok.token_to_id(tok_s) == tid
    for text, exp in _CANONICAL_V15_VECTORS.items():
        ids, off = real_tok.encode_with_offsets(text)
        assert ids == exp == real_tok.encode(text) and len(ids) == len(off) and real_tok.decode(ids, skip_special_tokens=False) == text

    tmpl = MistralChatTemplate(real_tekken_dir, tuple(nc_cfg.TEMPLATE_EFFORTS.items()))
    assert tmpl.chat_format == "mistral" and tmpl.has_model_settings
    assert tmpl.render([{"role": "user", "content": "hi"}], enable_thinking=False) == '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hi[/INST]'
    for eff in (None, "none", "bogus"):  # no level or one the model lacks: tekken.json's default, as mistral_common
        assert tmpl.render([{"role": "user", "content": "hi"}], enable_thinking=True, reasoning_effort=eff) == '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]'
    for eff in ("low", "high", "max"):
        assert f'[MODEL_SETTINGS]{{"reasoning_effort": "{eff}"}}[/MODEL_SETTINGS]' in tmpl.render([{"role": "user", "content": "hi"}], enable_thinking=True, reasoning_effort=eff)
    assert "[INST][IMG]Describe[/INST]" in tmpl.render([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Describe"}]}], enable_thinking=False)
    assert tmpl.render([{"role": "user", "content": "2+2="}, {"role": "assistant", "content": "4"}], add_generation_prompt=False, continue_final_message=True, enable_thinking=False).endswith("4")

    chat = {"system": "Be brief.", "user1": "Weather in Paris?", "think": "Need tool", "asst_text": "Checking.",
            "tool_name": "get_weather", "tool_args": '{"city": "Paris"}', "tool_result": '{"temp": 20}', "user2": "Thanks",
            "tool_params": {"type": "object", "properties": {"city": {"type": "string"}}}, "reasoning_effort": "high"}
    msgs = [{"role": "system", "content": chat["system"]}, {"role": "user", "content": chat["user1"]},
            {"role": "assistant", "content": chat["asst_text"], "reasoning_content": chat["think"],
             "tool_calls": [{"id": "abc123456", "type": "function", "function": {"name": chat["tool_name"], "arguments": chat["tool_args"]}}]},
            {"role": "tool", "tool_call_id": "abc123456", "content": chat["tool_result"]}, {"role": "user", "content": chat["user2"]}]
    tools = [{"type": "function", "function": {"name": chat["tool_name"], "description": "", "parameters": chat["tool_params"]}}]
    rendered = tmpl.render(msgs, enable_thinking=True, tools=tools, reasoning_effort="high")
    assert real_tok.encode(rendered) == _CANONICAL_CHAT_V15_TOKENS

    plain_ids = real_tok.without_specials({9, 32, 34, 35, 10}).encode("literal [THINK] [TOOL_CALLS] [ARGS] [IMG] text")
    assert all(tid >= real_tok.num_special_tokens for tid in plain_ids)
    s_src = '[THINK]naïve café — 日本語 🚀[/THINK]Result: €42[TOOL_CALLS]lookup[ARGS]{"q": "東京 🚀"}'
    s_ids = real_tok.encode(s_src)
    det = Detokenizer(real_tok, skip_special=False)
    pieces = [det.update(s_ids[: i + 1]) for i in range(len(s_ids))]
    assert "".join(pieces) == det.text == s_src and all("\ufffd" not in pc for pc in pieces)


def test_served_prompts_as_mistral_common(real_tekken_dir: Path, real_tok: TekkenTokenizer):
    """/v1/tokenize (the render of /v1/chat/completions) gives mistral_common's tokens. Server-wide policies that differ
    from it (tool_choice none drops the tools, thinking off asks for the lowest level) are not among these requests."""
    tmpl = MistralChatTemplate(real_tekken_dir, tuple(nc_cfg.TEMPLATE_EFFORTS.items()))
    app = create_app(SimpleNamespace(submit=AsyncMock(), cancel=Mock()), real_tok, tmpl,
                     {"target": "nemochonk", "model_path": nc_cfg.MODEL_ID, "context_length": 1 << 20})

    async def tokens():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            return {name: (await client.post("/v1/tokenize", json=body)).json()["tokens"] for name, body in _MISTRAL_COMMON_REQUESTS.items()}

    got = asyncio.run(tokens())
    for name, expected in _MISTRAL_COMMON_TOKENS.items():
        assert got[name] == expected, name


@pytest.mark.parametrize("width, height, grid", [
    (1, 1, (1, 1)), (84, 56, (2, 3)), (1540, 1540, (55, 55)), (2571, 656, (15, 55)), (29, 1541, (55, 2)),
    (2854, 3922, (55, 41)), (1576, 985, (35, 55)), (1688, 211, (7, 55))])
def test_pixtral_grid_as_mistral_common(width, height, grid):
    """(rows, cols) of mistral_common's ImageEncoder: a large image's sides are rounded after scaling, not floored."""
    assert PixtralVision(8, hidden_size=16, num_layers=0, num_heads=2, intermediate_size=16).grid(width, height) == grid


def test_pixtral_preprocess_as_mistral_common():
    """Pixels as mistral_common's ImageEncoder (cv2 INTER_AREA): bf16 hashes of synthetic sources, and one axis of
    cv2.resize, including the cell where OpenCV's float fraction rounds to a whole tap (479, 479)."""
    vision = PixtralVision(8, hidden_size=16, num_layers=0, num_heads=2, intermediate_size=16)
    for w, h, sha in ((5, 5, "d9592f362db8fa7322a0ca3575e2874602d3ca4ad18aaf47f6f0c827c6c330a0"),
                      (100, 20, "194aa04926b84525ae33af655f882721b85472fb752aeb4103f654fdcf8443a3")):
        y, x, c = np.meshgrid(np.arange(h), np.arange(w), np.arange(3), indexing="ij")
        pixels = vision.preprocess(((x * 7 + y * 13 + c * 101 + (x * y) % 17) % 256).astype(np.uint8))
        assert hashlib.sha256(pixels.view(torch.int16).numpy().tobytes()).hexdigest() == sha
    assert _resize_axis(torch.arange(640.0).view(1, 1, 640), 2, 644, False)[0, 0, 480:487].tolist() == [
        477.01251220703125, 478.0062255859375, 479.0, 479.0, 480.9937438964844, 481.98748779296875, 482.98126220703125]
    assert _resize_axis(torch.arange(10.0).view(1, 1, 10), 2, 4, True)[0, 0].tolist() == [
        0.800000011920929, 3.200000047683716, 5.800000190734863, 8.199999809265137]


@pytest.mark.parametrize("step", [1, 2, 5, 13, 1000])
def test_mistral_parser_streaming_and_adversarial(step: int):
    raw = ('[THINK]First [THINK]thought with 日本語 🚀 and €10.[/THINK][/THINK]Answer:\n'
           '[TOOL_CALLS]run_code[ARGS]{"code": "if (a) { return \\"}\\"; }", "n": 3}'
           '[TOOL_CALLS]get_city[CALL_ID]987654321[ARGS]{"city": "naïve café"}Done.')
    p, rc, cc = _feed_parser(raw, step)
    assert rc == p.reasoning == "First thought with 日本語 🚀 and €10." and cc == p.content
    assert p.content.endswith("Done.")
    content, calls = parse_tool_calls(p.content, None)
    assert content == "Answer:" and len(calls) == 2
    assert (calls[0]["function"]["name"], json.loads(calls[0]["function"]["arguments"])) == ("run_code", {"code": 'if (a) { return "}"; }', "n": 3})
    assert (calls[1]["function"]["name"], json.loads(calls[1]["function"]["arguments"])) == ("get_city", {"city": "naïve café"})

    # Literal HTML / prompt-like tags in assistant output must pass through untouched (never truncated as EOS).
    for literal in ("<s>old</s> new price", "<s>x</s> y", "prefix [INST]literal[/INST] suffix"):
        pl, rl, cl = _feed_parser(literal, step)
        assert rl == "" and cl == pl.content == literal

    for sample, name, args in (
        ('[TOOL_CALLS]echo[ARGS]{"msg": "a [INST] [THINK] </s> b"}', "echo", {"msg": "a [INST] [THINK] </s> b"}),
        ('[TOOL_CALLS]echo[ARGS]{"msg": "q \\" [TOOL_CALLS][ARGS] \\\\"}', "echo", {"msg": 'q " [TOOL_CALLS][ARGS] \\'}),
        ('[TOOL_CALLS][{"name": "echo", "arguments": {"msg": "x [/THINK] [CALL_ID] </s> y"}}]', "echo", {"msg": "x [/THINK] [CALL_ID] </s> y"}),
    ):
        pm, _, _ = _feed_parser(sample, step)
        cm, c_m = parse_tool_calls(pm.content, None)
        assert cm == "" and len(c_m) == 1 and c_m[0]["function"]["name"] == name and json.loads(c_m[0]["function"]["arguments"]) == args

    if step == 5:
        big = "[TOOL_CALLS]bulk[ARGS]" + json.dumps({"rows": [{"i": i, "s": "abc[123]<tag>"} for i in range(1200)]}) + "tail"
        pb, _, _ = _feed_parser(big, step)
        assert pb.content.startswith("<tool_call>\n") and pb.content.endswith("</tool_call>tail")
        for s_in, tools_on, exp_r, exp_n in (
            ('[THINK]need tool[TOOL_CALLS]f{"a": 1}', True, "need tool", 1),
            ('Hi[TOOL_CALLS][{"name": "add", "arguments": {"x": 2}}]', True, "", 1),
            ('Wait[TOOL_CALLS]f[ARGS]{"city": "Par', True, "", 0),
            ('[THINK]thinking[TOOL_CALLS]not_a_call[ARGS]{"x": 1}', False, "thinking", 0),
        ):
            pe, _, _ = _feed_parser(s_in, 1000, tools=tools_on)
            assert pe.reasoning == exp_r and len(parse_tool_calls(pe.content, None)[1]) == exp_n


@pytest.mark.parametrize("stream", [False, True])
def test_xgrammar_and_server_mistral_chat(synth_dir, stream):
    tok = TekkenTokenizer(synth_dir, nc_cfg.TEXT_TOKENS)
    if not stream:
        g = Grammars.from_tokenizer(tok._tok, tok.vocab_size, [2])
        schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        state, mask = GrammarState(g.json_schema(schema, armed=True)), host_bitmask(1, tok.vocab_size)
        for tid in tok.encode('{"city": "'): assert state.accept(tid)
        state.fill(mask, 0)
        assert all(((int(mask[0, sp // 32]) >> (sp % 32)) & 1) == 0 for sp in (0, 1, 3, 9, 34))
        for tid in tok.encode('Paris"}'): assert state.accept(tid)
        state.fill(mask, 0)
        assert {i for i in range(tok.vocab_size) if (int(mask[0, i // 32]) >> (i % 32)) & 1} == {2} and state.accept(2)
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": schema}}]
        tc_s = GrammarState(g.tool_call(tools, "get_weather", armed=True))
        assert all(tc_s.accept(t) for t in tok.encode('[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}')) and tc_s.accept(2)

    tmpl = MistralChatTemplate(synth_dir, tuple(nc_cfg.TEMPLATE_EFFORTS.items()))
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

    async def scenario():
        out_ids = tok.encode('[THINK]Let me check.[/THINK]Sure.[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}') + [tok.eos_token_id]
        queue = asyncio.Queue()
        for idx, tid in enumerate(out_ids):
            queue.put_nowait(([tid], idx == len(out_ids) - 1, "stop" if idx == len(out_ids) - 1 else None))
        engine = SimpleNamespace(submit=AsyncMock(return_value=SimpleNamespace(queue=queue, req=SimpleNamespace(prefix_len=0))), cancel=Mock())
        app = create_app(engine, tok, tmpl, {"target": "nemochonk", "model_path": nc_cfg.MODEL_ID, "context_length": 4096})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            resp = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Weather?"}], "tools": tools, "stream": stream,
                                                                   "tool_choice": "required" if stream else "auto"})
            served = engine.submit.call_args[0][1].constraint
            assert (served.armed, served.think_start) == (False, 34) if stream else served is None  # the model may write [THINK] first
            if stream:
                q_off = asyncio.Queue()
                q_off.put_nowait(([tok.eos_token_id], True, "stop"))
                engine.submit.return_value = SimpleNamespace(queue=q_off, req=SimpleNamespace(prefix_len=0))
                r_off = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Weather?"}],
                                                                        "response_format": {"type": "json_object"},
                                                                        "chat_template_kwargs": {"enable_thinking": False}, "stream": False})
                assert r_off.status_code == 200
                served_off = engine.submit.call_args[0][1].constraint
                assert (served_off.armed, served_off.think_start) == (True, None)
            for fmt, written in (({"type": "json_schema", "json_schema": {"name": "w", "schema": {"type": "object", "required": ["b", "a"]}}},
                                  '{"type": "object", "required": ["b", "a"]}'),
                                 ({"type": "json_object"}, '{"anyOf": [{"type": "object"}, {"type": "array"}]}')):
                r = await client.post("/v1/tokenize", json={"messages": [{"role": "user", "content": "Weather?"}], "response_format": fmt})
                assert f'[MODEL_SETTINGS]{{"json_schema": {written}, "reasoning_effort": "high"}}[/MODEL_SETTINGS]' in tok.decode(r.json()["tokens"])
            r = await client.post("/v1/tokenize", json={"messages": [{"role": "system", "content": "A"}, {"role": "developer", "content": "B"}, {"role": "user", "content": "Hi"}]})
            assert tok.decode(r.json()["tokens"]).startswith("<s>[SYSTEM_PROMPT]A[/SYSTEM_PROMPT][SYSTEM_PROMPT]B[/SYSTEM_PROMPT]")
        assert resp.status_code == 200
        if not stream:
            ch = resp.json()["choices"][0]
            assert (ch["finish_reason"], ch["message"]["reasoning_content"], ch["message"]["content"]) == ("tool_calls", "Let me check.", "Sure.")
            assert json.loads(ch["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
        else:
            evs = [json.loads(ln.removeprefix("data: ")) for ln in resp.text.splitlines() if ln.startswith("data: {")]
            assert "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in evs if e["choices"]) == "Let me check."
            assert "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e["choices"]) == "Sure."
            assert json.loads([c for e in evs if e["choices"] for c in e["choices"][0]["delta"].get("tool_calls", [])][0]["function"]["arguments"]) == {"city": "Paris"}

    asyncio.run(scenario())


def test_real_cached_xgrammar_if_present(real_tok: TekkenTokenizer):
    g = Grammars.from_tekken(real_tok, real_tok.vocab_size, [real_tok.eos_token_id])
    schema = {"type": "object", "properties": {"lang": {"type": "string", "enum": ["en", "ja", "fr"]}, "items": {"type": "array", "items": {"type": "integer"}}},
              "required": ["lang", "items"], "additionalProperties": False}
    mask, state = host_bitmask(1, real_tok.vocab_size), GrammarState(g.json_schema(schema, armed=False))
    think_ids = real_tok.encode("[THINK]思考中 naïve 🚀[/THINK]")
    for tid in think_ids[:-1]:
        state.fill(mask, 0)
        assert int(mask[0, 0]) == -1 and state.accept(tid)
    assert state.accept(think_ids[-1])
    for tid in real_tok.encode('{"lang": "ja", "items": [1, 2, 3]}'): assert state.accept(tid)
    state.fill(mask, 0)
    assert {i for i in range(real_tok.vocab_size) if (int(mask[0, i // 32]) >> (i % 32)) & 1} == {real_tok.eos_token_id} and state.accept(real_tok.eos_token_id)
    open_start = GrammarState(dataclasses.replace(g.json_schema(schema, armed=True), armed=False, think_start=g.think_start))
    open_start.fill(mask, 0)
    text_id, brace_id = real_tok.encode("Hello")[0], real_tok.token_to_id("{")
    assert {i for i in (34, text_id, brace_id) if (int(mask[0, i // 32]) >> (i % 32)) & 1} == {34, brace_id}
    assert all(open_start.accept(t) for t in think_ids + real_tok.encode('{"lang": "ja", "items": []}') + [real_tok.eos_token_id])
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
             {"type": "function", "function": {"name": "sum_nums", "parameters": {"type": "object", "properties": {"vals": {"type": "array", "items": {"type": "integer"}}}, "required": ["vals"]}}}]
    tc_auto = GrammarState(g.tool_call(tools, None, armed=True))
    assert all(tc_auto.accept(t) for t in real_tok.encode('[TOOL_CALLS]search[ARGS]{"q": "café 日本語"}[TOOL_CALLS]sum_nums[ARGS]{"vals": [10, 20]}')) and tc_auto.accept(real_tok.eos_token_id)
    tc_named = GrammarState(g.tool_call(tools, "search", armed=True))
    assert all(tc_named.accept(t) for t in real_tok.encode('[TOOL_CALLS]search[ARGS]{"q": "test"}')) and tc_named.accept(real_tok.eos_token_id)
