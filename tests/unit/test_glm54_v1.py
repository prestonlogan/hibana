"""Unit and v1-boundary tests for the standalone GLM-5.4 v1 engine."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from hibana.v1 import contract, registry
from hibana.v1.models.glm54.engine import prefill_spans
from hibana.v1.models.glm54.round import accept, adaptive_width, select_width, verify_widths

REPO = Path(__file__).resolve().parents[2]
V1_ROOT = REPO / "hibana" / "v1"
SHARED = sorted(
    p
    for p in V1_ROOT.rglob("*.py")
    if "models" not in p.relative_to(V1_ROOT).parts and p.name not in ("registry.py", "__main__.py")
)
GLM54_FILES = sorted((V1_ROOT / "models" / "glm54").rglob("*.py"))


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path}: relative import not allowed in hibana/v1"
            yield from (f"{node.module}.{a.name}" for a in node.names)


@pytest.mark.parametrize("path", SHARED, ids=lambda p: str(p.relative_to(V1_ROOT)))
def test_shared_v1_code_names_no_model(path: Path):
    imports = list(_imports(path))
    assert not [m for m in imports if m.startswith(("hibana.v1.models", "hibana.v1.registry", "hibana.model"))]
    assert "glm54" not in path.read_text().lower()


@pytest.mark.parametrize("path", GLM54_FILES, ids=lambda p: str(p.relative_to(V1_ROOT)))
def test_glm54_v1_boundaries(path: Path):
    imports = list(_imports(path))
    assert not [m for m in imports if m.startswith(("hibana.model.", "hibana.proposers."))]
    assert not [m for m in imports if m.startswith("hibana.v1.models.") and not f"{m}.".startswith("hibana.v1.models.glm54.")]


def test_launcher_modules_do_not_import_torch():
    code = (
        "import sys; "
        "from hibana.launch import settings; "
        "from hibana.v1 import registry; "
        "assert settings.model_config('glm54') is registry.settings('glm54').config; "
        "assert settings.profile_defaults('exact', 'glm54') == registry.profile('glm54', 'exact'); "
        "registry.chat('glm54'); "
        "assert 'torch' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_registry_and_contract():
    assert "glm54" in registry.ENGINES
    eng = registry.engine("glm54")
    assert isinstance(eng, contract.Engine)
    assert eng.name == "glm54"
    assert isinstance(eng.cache_policy, contract.CachePolicy)
    assert eng.cache_policy.grid == 512
    assert issubclass(eng.round, contract.Round)


def test_settings_profiles_and_chat():
    cfg = registry.settings("glm54")
    chat = registry.chat("glm54")
    assert chat.STOP_TOKENS == (154820, 154827, 154829)
    assert cfg.LOAD_PEAK_KIB > 0
    assert cfg.DEFAULTS["HIBANA_PROFILE"] == "exact"
    vals = {**cfg.DEFAULTS, **registry.profile("glm54", "exact")}
    assert list(cfg.problems(vals, tp=4)) == []
    for name in ("fast", "throughput"):
        with pytest.raises(ValueError, match="GLM-5.4 supports only the 'exact'"):
            registry.profile("glm54", name)
    assert list(cfg.problems(cfg.DEFAULTS, tp=1))
    assert list(cfg.problems({**cfg.DEFAULTS, "GLM54_PREFILL": "bogus"}, tp=4))
    assert list(cfg.problems({**cfg.DEFAULTS, "GLM54_ADAPT": "6@30+4@50"}, tp=4))


def test_adaptive_width_and_prefill_spans():
    policy = adaptive_width("4@50+5@40+6@30", 8)
    assert verify_widths(policy, 8) == (4, 5, 6, 8)
    assert int(select_width(torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]), policy, 8)) == 8
    assert int(select_width(torch.tensor([0.9, 0.8, 0.7, 0.49, 0.45, 0.4, 0.3]), policy, 8)) == 4
    assert int(select_width(torch.tensor([0.9, 0.8, 0.7, 0.55, 0.35, 0.32, 0.2]), policy, 8)) == 5
    assert int(select_width(torch.tensor([0.9, 0.8, 0.7, 0.55, 0.45, 0.25, 0.2]), policy, 8)) == 6
    # The first mismatch is replaced by the target. A full match earns its bonus.
    for width in verify_widths(policy, 8):
        target = torch.arange(width)
        for mismatch in range(width):
            draft = target[:-1].clone()
            if mismatch < width - 1:
                draft[mismatch] = 99
            assert accept(draft, target) == target[:mismatch + 1].tolist()
    spans = list(prefill_spans(15909, 8192, 512, join_tail=True))
    assert spans == [(0, 8192), (8192, 15909)]


def test_glm54_round_commits_only_verified_rows(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from hibana.v1.models.glm54.round import Glm54Round
    from hibana.v1.models.glm54.target import fabric
    from hibana.v1.models.glm54.target.redistribute import OUTPUT_RANK

    monkeypatch.setenv("GLM54_ADAPT", "4@50+5@40+6@30")
    monkeypatch.setenv("GLM54_VERIFY_ROWS", "8")
    monkeypatch.setattr(fabric, "broadcast", lambda data, src: data)
    taps = torch.arange(4).reshape(4, 1)
    model = SimpleNamespace(
        rank=OUTPUT_RANK, device=torch.device("cpu"), dflash=True, draft=Mock(),
        forward=Mock(return_value=(torch.tensor([10, 42, 12, 13]), taps)),
    )
    step = Glm54Round(model)
    step._propose = Mock(return_value=(torch.arange(10, 17), torch.zeros(7)))
    assert step.step(9, 100) == ([10, 42], 4)
    assert model.forward.call_args.args[0].tolist() == [9, 10, 11, 12]
    assert model.draft.ingest.call_args.args[0].tolist() == [[0], [1]]
    assert (step.rounds, step.proposed, step.accepted, step.relaxed_accepts) == (1, 3, 1, 0)

    # At the last KV slot, a single target row fits. No draft is proposed or counted.
    model.forward.return_value = (torch.tensor([8]), taps[:1])
    assert step.step(42, 102, max_rows=1) == ([8], 1)
    assert model.forward.call_args.args[0].tolist() == [42]
    step._propose.assert_called_once()
    assert step.rounds == 1 and model.draft.ingest.call_count == 2

    model.dflash, model.draft = False, None
    greedy = Glm54Round(model)
    assert greedy.step(9, 100) == ([8], 1)
    assert greedy.rounds == 0


def test_hibana_cli_and_settings_resolve_glm54(tmp_path: Path, monkeypatch):
    from hibana import cli, target as targets
    from hibana.launch import guard, preflight, settings
    from hibana.v1.models.glm54.draft import resolve_dir

    assert targets.get("glm54").family == "glm54"
    parser = cli.build_parser()
    root = tmp_path / "weights"
    (root / "target").mkdir(parents=True)
    target = targets.get("glm54")
    monkeypatch.setattr(targets.Target, "cache_root", lambda self: tmp_path)
    repo, revision = target.draft_pin("dflash2")
    snap = tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="draft rank"):
        resolve_dir(root, target)
    (snap / "model.safetensors").touch()
    assert resolve_dir(root, target) == snap
    (root / "draft").mkdir()
    assert resolve_dir(root, target) == root / "draft"
    assert resolve_dir(root, target, snap) == snap
    user_env = {"HOME": str(tmp_path), "GLM54_ROOT": str(root), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")}
    for flags in ([], ["--exact"]):
        args = parser.parse_args(["serve", "glm54", "--tp", "4", *flags])
        s = settings.resolve(args.target, args.profile, env=user_env, tp=args.tp)
        assert s.target == "glm54" and s.port == 30010
        assert guard.floor_kib(s.values) == 2 * 2**20 and guard.guard_kib(s.values) == 2**20
        assert preflight.load_peak_kib("glm54") + guard.floor_kib(s.values) == 110 * 2**20
        env = s.engine_env(None)
        assert env["HIBANA_PROFILE"] == s.profile == "exact"
        assert env["GLM54_FABRIC"] == "rdma" and env["GLM54_RDMA"] == "fast"
        assert env["GLM54_PREFILL_FABRIC"] == "both" and env["GLM54_PREFILL_BF16"] == "2"
        assert env["GLM54_ADAPT"] == "4@50+5@40+6@30"
        assert env["GLM54_ROUTER"] == "ordered" and env["GLM54_ROUTER_STORAGE"] == "packed"
        assert env["GLM54_PAIRED_EXPERT_LAYERS"] == "r3" and env["GLM54_DRAFT_COMPACT"] == "1"
        assert env["GLM54_DRAFT_TP"] == "2" and env["GLM54_PREFILL_GROUP"] == "4096"
        engine_args = s.engine_args(tp=4)
        assert engine_args[engine_args.index("--accept-default") + 1] == "off"
        assert "--accept-soft" not in engine_args
        assert env["GLM54_ROOT"] == str(root)
        assert env["GLM54_PREFILL"] == "paired" and env["GLM54_PREFILL_QUERY"] == "direct"
        assert env["GLM54_PREFILL_LONG"] == "paired" and env["GLM54_PREFILL_STRIPES"] == "1"
        assert env["GLM54_PREFILL_SHARED"] == "1"
        assert env["GLM54_PREFILL_TMA"] == "1" and env["GLM54_PREFILL_TMA_UP"] == "1"
        assert preflight.ensure_snapshots(s, fetch=False) == []

    for name in ("fast", "throughput"):
        args = parser.parse_args(["serve", "glm54", "--tp", "4", f"--{name}"])
        with pytest.raises(ValueError, match="GLM-5.4 supports only the 'exact'"):
            settings.resolve(args.target, args.profile, env=user_env, tp=args.tp)
        with pytest.raises(ValueError, match="GLM-5.4 supports only the 'exact'"):
            settings.resolve("glm54", env={**user_env, "HIBANA_PROFILE": name})
        assert settings.resolve("glm54", "exact", env={**user_env, "HIBANA_PROFILE": name}).profile == "exact"

    for relaxed in ({"HIBANA_ACCEPT_DEFAULT": "2:0.5"}, {"HIBANA_ACCEPT_SOFT": "0.25"}):
        with pytest.raises(ValueError, match="requires exact acceptance"):
            settings.resolve("glm54", env={**user_env, **relaxed})
    monkeypatch.setenv("HIBANA_CONFIG_FILE", user_env["HIBANA_CONFIG_FILE"])
    args = parser.parse_args(["engine", "--target", "glm54", "--tp", "4", "--accept-soft", "0.25"])
    with pytest.raises(ValueError, match="requires exact acceptance"):
        cli.resolved_engine_env(args)

    # An explicit diagnostic override must not start an incompatible BF16 channel on the ring.
    ordered = {**user_env, "GLM54_RDMA": "ordered"}
    assert settings.resolve("glm54", env=ordered).values["GLM54_PREFILL_BF16"] == "0"
    with pytest.raises(ValueError, match="GLM54_PREFILL_BF16 requires"):
        settings.resolve("glm54", env={**ordered, "GLM54_PREFILL_BF16": "2"})

    # --spec 0 disables adaptive/split-FC draft flags cleanly so startup never crashes.
    s_nospec = settings.resolve("glm54", env={**user_env, "HIBANA_SPEC": "0"}, tp=4)
    assert s_nospec.spec == 0 and s_nospec.values["GLM54_DRAFT_FC"] == "1" and s_nospec.values["GLM54_ADAPT"] == "off"
    assert s_nospec.values["GLM54_DRAFT_COMPACT"] == "0"
    for override in ({"GLM54_DRAFT_TP": "1"}, {"GLM54_DRAFT_SHORT": "0"}, {"GLM54_DRAFT_COMPACT": "0"}):
        assert settings.resolve("glm54", env={**user_env, **override}).values["GLM54_DRAFT_COMPACT"] == "0"

    # GLM54_* env vars never leak into other targets.
    s_other = settings.resolve("27b", env=user_env)
    assert s_other.profile == "fast"
    assert not any(k.startswith("GLM54_") for k in s_other.engine_env(None))

    # Packed routers reconstruct the FP32 weights without rounding away checkpoint bits.
    from hibana.v1.models.glm54.target.kernels import ordered_router
    from hibana.v1.models.glm54.target.kernels.prefill_shared import pack

    router = torch.randn(256, 6144, dtype=torch.bfloat16)
    assert torch.equal(ordered_router.unpack(ordered_router.pack(router)), router.float())
    gate = torch.randn(512, 6144, dtype=torch.bfloat16)
    up = torch.randn(512, 6144, dtype=torch.bfloat16)
    down = torch.randn(6144, 512, dtype=torch.bfloat16)
    pair, gate_v, up_v = pack(gate, up, down)
    assert pair.shape == (1024, 6144) and torch.equal(gate_v, gate) and torch.equal(up_v, up)

    # Client-side resolution without explicit tp defaults to tp=4 (so status/stop/logs/chat work).
    client_s = settings.resolve("glm54", env=user_env)
    assert client_s.target == "glm54" and client_s.port == 30010 and client_s.service == "hibana-glm54"

    # Explicit single-Spark or 2-Spark serving is cleanly refused before weight load.
    with pytest.raises(ValueError, match="tp == 4"):
        settings.resolve("glm54", env=user_env, tp=1)
    with pytest.raises(ValueError, match="tp == 4"):
        settings.resolve("glm54", env=user_env, tp=2)


def test_glm54_engine_loop_streaming():
    import asyncio
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from hibana.api.server import create_app
    from hibana.engine.sampler import SamplingParams
    from hibana.v1.models.glm54.loop import Glm54EngineLoop

    class FakeEngine:
        speculate = True
        prefix = [1, 2]
        window_state = None
        prompt_state = None
        model = SimpleNamespace(capacity=1024)

        def generate(self, input_ids, max_new_tokens, emit, *, stop_at_eos=False):
            del input_ids, stop_at_eos
            emit(42)
            emit([43, 44][: max_new_tokens - 1])
            return {"cached_tokens": 2, "verify_steps": 1, "drafted_tokens": 2, "accepted_tokens": 1}

    class FakeTok:
        def encode(self, text: str) -> list[int]:
            return [10, 11]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return " ".join(f"t{i}" for i in ids)

    async def run_check():
        loop = Glm54EngineLoop(FakeEngine())
        loop.start()
        try:
            assert loop.healthy
            ticket = await loop.submit([10, 11], SamplingParams(max_new_tokens=3))
            got = []
            while True:
                toks, done, reason = await ticket.queue.get()
                got.extend(toks)
                if done:
                    assert reason == "length"
                    break
            assert got == [42, 43, 44]
            assert ticket.req.prefix_len == 2 and ticket.req.spec_rounds == 1
            await loop.flush_cache()
            assert loop.stats()["finished"] == 1
            assert loop.sched.ex.spec.stats()["rounds"] == 1
        finally:
            loop.drain(timeout=5)
            loop.thread.join(timeout=5)

    asyncio.run(run_check())

    # End-to-end FastAPI create_app check over HTTP (/health, /get_server_info, /generate).
    loop = Glm54EngineLoop(FakeEngine())
    loop.start()
    app = create_app(
        loop,
        FakeTok(),
        SimpleNamespace(chat_format="glm", efforts=None, render=lambda *a, **k: "hi"),
        {
            "engine": "hibana",
            "target": "glm54",
            "model_path": "RadixArk/GLM-5.4-NVFP4",
            "context_length": 1024,
            "tp_size": 4,
            "max_running_requests": 1,
            "speculative": {"algorithm": "dflash2", "draft": "dflash2", "draft_precision": "bf16", "num_draft_tokens": 7},
        },
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        info = client.get("/get_server_info").json()
        assert info["target"] == "glm54" and info["spec_stats"]["rounds"] == 0
        for relaxed in ({"accept_top_k": 2, "accept_margin": 1.0}, {"accept_soft": 0.5}):
            resp = client.post("/generate", json={"input_ids": [10, 11], "sampling_params": relaxed})
            assert resp.status_code == 400 and "relaxed acceptance" in resp.text
        resp = client.post("/generate", json={"input_ids": [10, 11], "sampling_params": {"max_new_tokens": 3}})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["output_ids"] == [42, 43, 44]
        assert body["meta_info"]["cached_tokens"] == 2
        assert body["meta_info"]["spec_verify_ct"] == 1
        assert client.get("/get_server_info").json()["spec_stats"]["rounds"] == 1

        # Default /v1/chat/completions (no max_tokens) and clamped /v1/messages (max_tokens > context) must succeed.
        chat_resp = client.post("/v1/chat/completions", json={"model": "glm54", "messages": [{"role": "user", "content": "hi"}]})
        assert chat_resp.status_code == 200, chat_resp.text
        msg_resp = client.post("/v1/messages", json={"model": "glm54", "max_tokens": 32000, "messages": [{"role": "user", "content": "hi"}]})
        assert msg_resp.status_code == 200, msg_resp.text

        # Out-of-range /generate token IDs and unsupported response_format must return 400 (never crash the loop).
        assert client.post("/generate", json={"input_ids": [-1], "sampling_params": {"max_new_tokens": 2}}).status_code == 400
        assert client.post("/generate", json={"input_ids": [200000], "sampling_params": {"max_new_tokens": 2}}).status_code == 400
        assert client.post(
            "/v1/chat/completions",
            json={"model": "glm54", "messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}},
        ).status_code == 400


def test_tp_rank_env_gloo_ifname_uv_lookup_and_preflight_summary(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from hibana.launch import preflight, settings, tp

    s = settings.resolve(
        "glm54",
        "exact",
        env={"HOME": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")},
        tp=4,
    )
    assert s.get("HIBANA_HOST_FLOOR_GIB") == "2"

    env = tp.rank_env(s, None, "enp1s0f0np0", tp=4)
    assert env["NCCL_SOCKET_IFNAME"] == "enp1s0f0np0"
    assert env["GLOO_SOCKET_IFNAME"] == "enp1s0f0np0"

    text = preflight.summary(s, {"gpu": "NVIDIA GB10", "memory": "121 GiB"}, None, tp=4)
    assert "acceptance: greedy off, sampled exact" in text

    # tp.setup must prefer ~/.local/bin/uv and never scp /snap/bin/uv to peers.
    local_uv = tmp_path / ".local" / "bin" / "uv"
    local_uv.parent.mkdir(parents=True)
    local_uv.write_text("#!/bin/sh\n")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(tp.shutil, "which", lambda name: "/snap/bin/uv" if name == "uv" else None)
    copied: list[list[str]] = []

    def fake_ssh(host, cmd, **kw):
        del host, kw
        rc = 1 if "test -x ~/.local/bin/uv" in cmd else 0
        return SimpleNamespace(returncode=rc, stdout=str(tmp_path))

    monkeypatch.setattr(tp, "ssh", fake_ssh)
    monkeypatch.setattr(tp, "run", lambda cmd, **kw: copied.append(list(cmd)))
    monkeypatch.setattr(tp, "_ensure_local_ibverbs", lambda log=print: None)
    tp.setup(s, "peer1", None, log=lambda *a: None, models=False, remote_home=tmp_path, check_local_ibverbs=False)
    assert any(cmd[0] == "scp" and cmd[2] == str(local_uv) for cmd in copied), copied
