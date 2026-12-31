"""End-to-end HTTPS/TLS and GLM-5.4 HTTP request readiness tests (CPU-only)."""

from __future__ import annotations

import json
import os
import socket
import ssl
import stat
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn

from hibana import cli
from hibana.api.chat_template import ChatTemplate
from hibana.api.parsers.tools import parse_tool_calls
from hibana.api.server import create_app
from hibana.launch import ctl, settings, tls
from hibana.v1.models.glm54.loop import Glm54EngineLoop


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_tls_self_signed_and_validation(tmp_path: Path):
    cert, key, ca = tls.prepare_server_tls(
        https=True, ssl_certfile=None, ssl_keyfile=None, results=tmp_path, host="0.0.0.0"
    )
    assert cert and key and ca is None
    cert_p, key_p = Path(cert), Path(key)
    assert cert_p.is_file() and key_p.is_file()
    assert stat.S_IMODE(key_p.stat().st_mode) == 0o600
    # Idempotent reuse without regenerating.
    mtime = cert_p.stat().st_mtime_ns
    cert2, key2, _ = tls.prepare_server_tls(https=True, ssl_certfile=None, ssl_keyfile=None, results=tmp_path)
    assert (cert2, key2) == (cert, key) and cert_p.stat().st_mtime_ns == mtime

    with pytest.raises(ValueError, match="must both be set"):
        tls.prepare_server_tls(https=True, ssl_certfile=cert, ssl_keyfile=None, results=tmp_path)
    with pytest.raises(FileNotFoundError):
        tls.prepare_server_tls(https=True, ssl_certfile=tmp_path / "missing.crt", ssl_keyfile=key, results=tmp_path)

    # Every local non-link-local IP is embedded in the self-signed SAN for direct-IP LAN HTTPS access.
    san = tls._san_entries("0.0.0.0")
    assert "IP:127.0.0.1" in san and "DNS:localhost" in san
    for ip in tls._local_ips():
        assert f"IP:{ip}" in san


def test_tp_link_resolves_ssh_aliases(monkeypatch):
    from hibana.launch import tp

    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        if cmd[:2] == ["ssh", "-G"]:
            return SimpleNamespace(returncode=0, stdout="user worker\nhostname 192.0.2.22\n")
        assert cmd == ["ip", "-o", "route", "get", "192.0.2.22"]
        return SimpleNamespace(returncode=0, stdout="192.0.2.22 dev enP7s7 src 192.0.2.17 uid 1000\n")

    monkeypatch.setattr(tp.subprocess, "run", fake_run)
    assert tp.link(["peer1", "peer2", "peer3"]) == ("192.0.2.17:29500", "enP7s7")


def test_https_settings_and_cli_flags(tmp_path: Path):
    env = {"HOME": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env"), "HIBANA_RESULTS": str(tmp_path / "res")}
    s = settings.resolve("27b", "fast", overrides={"HIBANA_HTTPS": "1"}, env=env)
    assert s.https and s.scheme == "https" and s.url == "https://127.0.0.1:30001"
    assert "--https" in s.engine_args()
    assert s.engine_env(None)["HIBANA_HTTPS"] == "1"

    parser = cli.build_parser()
    args = parser.parse_args(["serve", "glm54", "--tp", "4", "--https", "--host", "0.0.0.0"])
    assert (args.target, args.tp, args.https, args.host) == ("glm54", 4, True, "0.0.0.0")

    sg = settings.resolve("glm54", overrides={"HIBANA_HTTPS": "1"}, env=env, tp=4)
    assert sg.https and sg.url == "https://127.0.0.1:30010"

    with pytest.raises(ValueError, match="must be set together"):
        settings.resolve("27b", "fast", overrides={"HIBANA_SSL_CERTFILE": str(tmp_path / "c.pem")}, env=env)


def test_glm54_tool_parser_and_template(tmp_path: Path):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                },
            },
        }
    ]
    raw = "Checking now.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
    content, calls = parse_tool_calls(raw, tools)
    assert content == "Checking now."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo", "days": 3}

    # Truncated GLM tool call arguments must be rejected rather than silently dropped.
    truncated = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</tool_call>"
    _, bad_calls = parse_tool_calls(truncated, tools)
    assert bad_calls == []

    # Verify ChatTemplate handles `tojson(ensure_ascii=False)` and closes `<think>` when thinking is off.
    tpl_dir = tmp_path / "tpl"
    tpl_dir.mkdir()
    (tpl_dir / "chat_template.jinja").write_text(
        "{% if tools %}{{ tools[0] | tojson(ensure_ascii=False) }}{% endif %}<|assistant|><think>"
    )
    tmpl = ChatTemplate(tpl_dir, chat_format="glm")
    rendered_off = tmpl.render([{"role": "user", "content": "hi"}], enable_thinking=False, tools=tools)
    assert "get_weather" in rendered_off and rendered_off.endswith("<think></think>")
    rendered_on = tmpl.render([{"role": "user", "content": "hi"}], enable_thinking=True, tools=tools)
    assert "get_weather" in rendered_on and rendered_on.endswith("<think>")


def test_live_https_roundtrip_and_verify(tmp_path: Path, monkeypatch):
    """Boot a real Uvicorn HTTPS server over TLS and verify /health, /get_server_info,
    /v1/models, /v1/chat/completions (reasoning + tools + streaming), /v1/messages,
    /generate, ctl.server_info, and ctl.verify."""
    cert, key, _ = tls.prepare_server_tls(https=True, ssl_certfile=None, ssl_keyfile=None, results=tmp_path)
    port = _free_port()

    vocab = {
        1: "thought",
        2: "</think>",
        3: "HIBANA_OK",
        4: "<tool_call>ping<arg_key>n</arg_key><arg_value>2</arg_value></tool_call>",
    }

    class FakeTok:
        def encode(self, text: str) -> list[int]:
            if "TOOL" in text:
                return [10, 99]
            if "SLOW" in text:
                return [10, 88]
            if text.endswith("</think>"):
                return [10, 77]
            return [10, 11]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(vocab.get(i, "") for i in ids)

    tpl_dir = tmp_path / "tpl"
    tpl_dir.mkdir()
    (tpl_dir / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.content }}{% endfor %}<|assistant|><think>"
    )
    tmpl = ChatTemplate(tpl_dir, chat_format="glm")

    cancel_done = threading.Event()

    class FakeGlmEngine:
        speculate = True
        verify_rows = 8
        prefix = None
        window_state = None
        prompt_state = None
        model = SimpleNamespace(capacity=1024)

        def generate(self, input_ids, max_new_tokens, emit, *, stop_at_eos=False, stop_token_ids=None, should_stop=None):
            del stop_at_eos, stop_token_ids
            slow = 88 in input_ids
            if 77 in input_ids:
                seq = [3]
            elif 99 in input_ids:
                seq = [1, 2, 4]
            elif slow:
                seq = [1, 2] + [3] * 20
            else:
                seq = [1, 2, 3]
            emit(seq[0])
            emitted = 1
            for tok in seq[1:]:
                if emitted >= max_new_tokens:
                    break
                if slow:
                    time.sleep(0.02)
                if should_stop is not None and should_stop():
                    cancel_done.set()
                    break
                emit([tok])
                emitted += 1
            return {"cached_tokens": 0, "verify_steps": 1, "drafted_tokens": 2, "accepted_tokens": 1}

    loop = Glm54EngineLoop(FakeGlmEngine())
    loop.start()
    from hibana.v1.models.glm54.target import config as glm_cfg
    describe = {
        "engine": "hibana",
        "target": "glm54",
        "model_path": glm_cfg.MODEL_ID,
        "revision": glm_cfg.MODEL_REVISION,
        "context_length": 1024,
        "tp_size": 4,
        "max_running_requests": 1,
        "speculative": {"algorithm": "dflash2", "draft": "dflash2", "draft_precision": "bf16", "num_draft_tokens": 7},
        "kv_cache_dtype": "bfloat16",
        "tls": True,
    }
    app = create_app(loop, FakeTok(), tmpl, describe)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", ssl_certfile=cert, ssl_keyfile=key)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    ctx = ssl.create_default_context(cafile=cert)
    base = f"https://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=1, context=ctx) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.05)
    else:
        server.should_exit = True
        pytest.fail("HTTPS server failed to become healthy")

    try:
        # 1. Verified TLS /get_server_info & ctl.server_info auto-discovery (via config file as well as env)
        cfg_file = tmp_path / "hibana.env"
        cfg_file.write_text(f"HIBANA_SSL_CA_CERTS={cert}\n")
        monkeypatch.setenv("HIBANA_CONFIG_FILE", str(cfg_file))
        monkeypatch.delenv("HIBANA_SSL_CA_CERTS", raising=False)
        info = ctl.server_info(str(port))
        assert info is not None and info["tls"] is True and info["target"] == "glm54"
        monkeypatch.setenv("HIBANA_SSL_CA_CERTS", cert)

        # 2. ctl.verify against real HTTPS endpoint (tests /health, /get_server_info, /v1/models, /v1/chat/completions)
        s = settings.resolve(
            "glm54",
            overrides={"HIBANA_PORT": str(port), "HIBANA_HTTPS": "1", "HIBANA_SSL_CERTFILE": cert, "HIBANA_SSL_KEYFILE": key},
            env={"HOME": str(tmp_path), "HIBANA_RESULTS": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")},
            tp=4,
        )
        assert ctl.verify(base, s) == 0

        # 3. OpenAI /v1/chat/completions with GLM-5.4 tool call over HTTPS (non-streaming + streaming SSE)
        body = {
            "model": "RadixArk/GLM-5.4-NVFP4",
            "messages": [{"role": "user", "content": "run TOOL"}],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
        }
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
            res = json.loads(r.read())
        msg = res["choices"][0]["message"]
        assert msg["reasoning_content"] == "thought"
        assert res["choices"][0]["finish_reason"] == "tool_calls"
        assert msg["tool_calls"][0]["function"]["name"] == "ping"
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"n": 2}

        sbody = {
            "model": "RadixArk/GLM-5.4-NVFP4",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": True,
        }
        sreq = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(sbody).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(sreq, timeout=10, context=ctx) as r:
            sse_text = r.read().decode()
        assert "HIBANA_OK" in sse_text and "data: [DONE]" in sse_text

        # Stop sequence triggers clean mid-stream cancellation via should_stop().
        cbody = {
            "model": "RadixArk/GLM-5.4-NVFP4",
            "messages": [{"role": "user", "content": "run SLOW"}],
            "max_tokens": 16,
            "temperature": 0,
            "stop": ["</think>"],
            "stream": False,
        }
        creq = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(cbody).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(creq, timeout=10, context=ctx) as r:
            cres = json.loads(r.read())
        assert cres["choices"][0]["finish_reason"] == "stop"
        assert cancel_done.wait(timeout=2.0), "stop sequence should cancel remaining GLM-5.4 generation steps"

        # 4. Anthropic /v1/messages over HTTPS
        mbody = {
            "model": "claude-hibana-glm-5.4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        }
        mreq = urllib.request.Request(f"{base}/v1/messages", data=json.dumps(mbody).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(mreq, timeout=10, context=ctx) as r:
            mres = json.loads(r.read())
        assert any(b["type"] == "text" and b["text"] == "HIBANA_OK" for b in mres["content"])

        # 5. SGLang /generate over HTTPS
        greq = urllib.request.Request(
            f"{base}/generate",
            data=json.dumps({"input_ids": [10, 11], "sampling_params": {"max_new_tokens": 3}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(greq, timeout=10, context=ctx) as r:
            gres = json.loads(r.read())
        assert gres["output_ids"] == [1, 2, 3]
        assert gres["meta_info"]["spec_verify_ct"] == 1

        # 6. `hibana launch claude` exports HTTPS URL and combined CA bundle env vars (keeps system CAs)
        launched = []
        monkeypatch.setattr(ctl.shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(ctl.os, "execvpe", lambda file, command, env: launched.append((command, env)))
        ctl.cmd_launch(SimpleNamespace(harness="claude", args=[]), s)
        _, henv = launched[-1]
        assert henv["ANTHROPIC_BASE_URL"] == base
        assert henv["NODE_EXTRA_CA_CERTS"] == cert
        bundle = Path(henv["SSL_CERT_FILE"])
        assert bundle.is_file() and Path(cert).read_text().strip() in bundle.read_text()
        assert henv["REQUESTS_CA_BUNDLE"] == str(bundle)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        loop.drain(timeout=5)
        loop.thread.join(timeout=5)


def test_server_serve_https_dispatches_glm54(tmp_path: Path, monkeypatch):
    from hibana.api import server as api_server
    from hibana.v1.models.glm54 import loop as glm_loop

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("HIBANA_RESULTS", raising=False)
    captured: dict = {}

    def fake_serve_glm54(host, port, **kw):
        captured["host"] = host
        captured["port"] = port
        captured.update(kw)

    monkeypatch.setattr(glm_loop, "serve_glm54", fake_serve_glm54)
    api_server.serve("127.0.0.1", 30010, target="glm54", spec=7, proposer="dflash2", https=True)
    assert captured["host"] == "127.0.0.1" and captured["port"] == 30010
    assert Path(captured["ssl_certfile"]).is_file()
    assert Path(captured["ssl_keyfile"]).is_file()
    assert (Path(captured["ssl_keyfile"]).stat().st_mode & 0o777) == 0o600
