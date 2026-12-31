"""The refusal guard: repeated refusals of one tool get a reminder, then the server ends the turn."""
import json

import pytest

from hibana.api import refusal_guard
from tests.unit.test_messages_api import post, sse_events

REFUSAL = "This command requires approval"


def call(i, name="Bash", command="python3 test_calc.py"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps({"command": command})}}]}


def result(i, text=REFUSAL, is_error=None):
    message = {"role": "tool", "tool_call_id": f"c{i}", "content": text}
    if is_error is not None:
        message["is_error"] = is_error
    return message


def refused_turn(n, allowed_between=False):
    messages = [{"role": "user", "content": "Fix calc.py and run the test."}]
    for i in range(n):
        messages += [call(i), result(i, is_error=True)]
        if allowed_between:  # Claude Code lets read-only commands through between refused ones
            messages += [call(100 + i, command="ls"), result(100 + i, "calc.py\ntest_calc.py", is_error=False)]
    return messages


def test_refusals_count_one_tools_identical_refusals_since_the_users_message():
    r = refusal_guard.refusals(refused_turn(4, allowed_between=True))
    assert (r.tool, r.text, r.count) == ("Bash", REFUSAL, 4)
    messages = refused_turn(4) + [{"role": "user", "content": "OK, skip the test then."}, call(9), result(9, is_error=True)]
    assert refusal_guard.refusals(messages) is None  # a new user message starts over; one refusal is not a pattern
    reminder = {"role": "user", "content": "<system-reminder>\nkeep going\n</system-reminder>"}
    assert refusal_guard.refusals(refused_turn(2) + [reminder, call(5), result(5, is_error=True)]).count == 3


def test_refusals_match_harness_denials_and_ignore_normal_command_errors():
    # Normal failing commands and OS/network errors must never trip the guard, even with is_error=True.
    non_refusals = [
        "FAILED test_calc.py::test_add - AssertionError",
        "Exit code 1",
        "Exit code 143",
        "Exit code 255\nPermission denied (publickey).",
        "Exit code 255\nssh: connect to host 10.0.0.5 port 22: Connection refused",
        "Permission denied (publickey).",
        "curl: (7) Failed to connect to 127.0.0.1 port 8080: Connection refused",
        "OSError: [Errno 13] Permission denied: '/etc/shadow'",
        "chmod: changing permissions of 'foo': Operation not permitted",
        "HTTP 405 Method Not Allowed",
        "fatal: remote rejected main -> main",
    ]
    for text in non_refusals:
        msgs = [{"role": "user", "content": "go"}]
        for i in range(4):
            msgs += [call(i), result(i, text, is_error=True)]
        assert refusal_guard.refusals(msgs) is None, f"false positive on {text!r}"

    # Real harness permission denials (with or without is_error) must still be caught.
    harness_denials = [
        "This command requires approval",
        "Permission to use Bash has been denied.",
        "Auto mode is unavailable: destructive command, so Bash was not run",
        "The user doesn't want to proceed with this tool use.",
        "Tool call rejected by user",
        "Command is not allowed in this mode",
    ]
    for text in harness_denials:
        msgs = [{"role": "user", "content": "go"}]
        for i in range(3):
            msgs += [call(i), result(i, text)]  # OpenAI clients send no is_error
        r = refusal_guard.refusals(msgs)
        assert r is not None and r.count == 3, f"missed real refusal {text!r}"


@pytest.mark.parametrize("n,action", [(2, "generate"), (refusal_guard.NUDGE, "nudge"), (refusal_guard.STOP - 1, "nudge"), (refusal_guard.STOP, "stop")])
def test_decide(n, action):
    assert refusal_guard.decide(refused_turn(n), {})[0] == action
    assert refusal_guard.decide(refused_turn(n), {"refusal_guard": False})[0] == "generate"


def anthropic_turn(n):
    messages = [{"role": "user", "content": "Fix calc.py and run the test."}]
    for i in range(n):
        messages.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": "python3 test_calc.py"}}]})
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": REFUSAL, "is_error": True}]})
    return {"model": "claude-hibana", "max_tokens": 256, "messages": messages,
            "tools": [{"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}]}


def test_messages_nudge_adds_a_reminder_after_the_refusals(caplog):
    with caplog.at_level("WARNING", logger="hibana.api.server"):
        response, engine, tmpl = post(anthropic_turn(refusal_guard.NUDGE), "Done.")
    assert response.status_code == 200
    rendered = tmpl.render.call_args.args[0]
    assert rendered[-1]["role"] == "user" and "were refused with" in rendered[-1]["content"] and "`Bash`" in rendered[-1]["content"]
    assert "Hibana server" in rendered[-1]["content"]
    assert any("refusal_guard nudge: tool=Bash count=3" in rec.message for rec in caplog.records)
    engine.submit.assert_awaited_once()


@pytest.mark.parametrize("stream", [False, True])
def test_messages_stop_ends_the_turn_without_generating(stream):
    response, engine, _ = post({**anthropic_turn(refusal_guard.STOP), "stream": stream}, "never")
    assert response.status_code == 200
    engine.submit.assert_not_awaited()
    if stream:
        events = sse_events(response.text)
        assert [e["type"] for e in events][0] == "message_start" and events[-1]["type"] == "message_stop"
        assert any(e["type"] == "message_delta" and e["delta"]["stop_reason"] == "end_turn" for e in events)
        text = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
    else:
        assert response.json()["stop_reason"] == "end_turn"
        text = response.json()["content"][0]["text"]
    assert "refused 8 times" in text


@pytest.mark.parametrize("stream", [False, True])
def test_chat_stop_and_opt_out(stream):
    body = {"messages": refused_turn(refusal_guard.STOP, allowed_between=True), "max_tokens": 64, "stream": stream}
    response, engine, _ = post(body, "never", path="/v1/chat/completions")
    assert response.status_code == 200
    engine.submit.assert_not_awaited()
    if stream:
        chunks = [json.loads(line[6:]) for line in response.text.split("\n") if line.startswith("data: {")]
        assert "refused" in chunks[0]["choices"][0]["delta"]["content"] and chunks[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        assert "refused" in response.json()["choices"][0]["message"]["content"]
    response, engine, _ = post({**body, "refusal_guard": False}, "ok", path="/v1/chat/completions")
    engine.submit.assert_awaited_once()


def test_server_wide_refusal_guard_switch():
    from hibana.engine import config

    assert config.EngineConfig.from_env({}).refusal_guard is True
    assert config.EngineConfig.from_env({"HIBANA_REFUSAL_GUARD": "0"}).refusal_guard is False
    with config.using(config.EngineConfig(refusal_guard=False)):
        response, engine, tmpl = post(anthropic_turn(refusal_guard.STOP), "ok")
        assert response.status_code == 200
        engine.submit.assert_awaited_once()
        rendered = tmpl.render.call_args.args[0]
        assert "Hibana server refusal guard" not in rendered[-1].get("content", "")
