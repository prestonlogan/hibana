"""CPU-safe contracts, config/preflight, shard streaming, the 3-bit copies' read-ahead and MoE budget guards for
NemoChonk."""
from __future__ import annotations

import hashlib
import json
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hibana.engine import config as engine_config
from hibana.engine.config import EngineConfig
from hibana.engine.context import ForwardContext
from hibana.kernels import w3
from hibana.launch import preflight, settings as launch
from hibana.model.nemochonk import config as nc_cfg, moe as moe_mod
from hibana.model.nemochonk.attention import NemoChonkAttention
from hibana.model.nemochonk.gdp import NemoChonkGdp
from hibana.model.nemochonk.model import NemoChonk, load_nemochonk, w3_read_order
from hibana.model.nemochonk.moe import NemoChonkShortcutMoe
from hibana.model.nemochonk.wide_residual import rms_norm
from hibana.target import NEMOCHONK
from hibana.weights import files, mistral as mistral_weights, w3_checkpoint
from hibana.weights.w3_checkpoint import CalibratedWeights


def _synthetic_params() -> dict:
    return {
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": 262144, "tied_embeddings": False, "max_position_embeddings": 1048576,
        "nope": "nope", "hybrid_layer_pattern": nc_cfg.HYBRID_LAYER_PATTERN, "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096,
                "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "router_bias_space": "score"},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True},
    }


def test_nemochonk_geometry_pattern_and_config_validation(tmp_path):
    mixers, ffns = nc_cfg.parse_hybrid_layer_pattern(nc_cfg.HYBRID_LAYER_PATTERN)
    sublayers = nc_cfg.blocks_of_sublayers(nc_cfg.HYBRID_LAYER_PATTERN)
    assert len(nc_cfg.HYBRID_LAYER_PATTERN) == nc_cfg.NUM_SUBLAYERS == len(sublayers) == 72
    assert len(mixers) == len(ffns) == NEMOCHONK.num_layers == nc_cfg.NUM_LAYERS == 40
    assert mixers.count("linear_attention") == 32 and mixers.count("full_attention") == 8
    assert [i for i, f in enumerate(ffns) if f == "dense"] == [0, 1, 38, 39]
    assert [i for i, f in enumerate(ffns) if f == "none"] == [2, 6, 11, 16, 21, 26, 31, 35]
    assert sublayers[:9] == (0, 0, 1, 1, 2, 3, 3, 4, 4)
    for fn, bad in ((nc_cfg.parse_hybrid_layer_pattern, "M--"), (nc_cfg.blocks_of_sublayers, "EM")):
        with pytest.raises(ValueError):
            fn(bad)

    (tmp_path / "params.json").write_text(json.dumps(_synthetic_params()))
    assert nc_cfg.check_config(NEMOCHONK, tmp_path)["dim"] == 3072
    bad = _synthetic_params()
    bad["gdp"]["num_householder"] = 1
    (tmp_path / "params.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="num_householder"):
        nc_cfg.check_config(NEMOCHONK, tmp_path)


def test_nemochonk_launch_settings_and_preflight(tmp_path, monkeypatch):
    env = {"HOME": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")}
    for kw, msg in (({"overrides": {"HIBANA_KV_FORMAT": "nvfp4"}}, "FP8 KV cache only"), ({"tp": 2}, "one Spark"),
                    ({"overrides": {"HIBANA_SSM_STATE": "int8"}}, "HIBANA_SSM_STATE must be fp32"),
                    ({"overrides": {"HIBANA_DRAFT_VOCAB": "32768"}}, "no reduced draft vocabulary"),
                    ({"overrides": {"HIBANA_NEMOCHONK_LM_HEAD": "int4"}}, "HIBANA_NEMOCHONK_LM_HEAD"),
                    ({"overrides": {"HIBANA_NEMOCHONK_TRUNK": "int4"}}, "HIBANA_NEMOCHONK_TRUNK")):
        with pytest.raises(ValueError, match=msg):
            launch.resolve("nemochonk", "fast", env=env, **kw)
    with pytest.raises(ValueError, match="HIBANA_NEMOCHONK_TRUNK"):
        EngineConfig.from_env({"HIBANA_NEMOCHONK_TRUNK": "int4"})

    snap = tmp_path / "hub" / nc_cfg.MODEL_CACHE_KEY / "snapshots" / nc_cfg.MODEL_REVISION
    snap.mkdir(parents=True)
    for fn, txt in (("params.json", "{}"), ("tekken.json", "{}"),
                    ("consolidated.safetensors.index.json", json.dumps({"weight_map": {"w": "shard1.safetensors"}}))):
        (snap / fn).write_text(txt)
    assert preflight.snapshot_dir(tmp_path, nc_cfg.MODEL_ID, nc_cfg.MODEL_REVISION) is None
    (snap / "shard1.safetensors").write_bytes(b"")
    assert preflight.snapshot_dir(tmp_path, nc_cfg.MODEL_ID, nc_cfg.MODEL_REVISION) == snap
    assert preflight.load_peak_kib("nemochonk") == nc_cfg.WEIGHT_LOAD_PEAK_BYTES // 1024
    monkeypatch.setattr(preflight.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(preflight.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(preflight.subprocess, "run", lambda *a, **kw: type("R", (), {"stdout": "NVIDIA GB10, 12.1, 580.1\n"})())
    monkeypatch.setattr(preflight.Path, "is_file", lambda p: True)
    monkeypatch.setattr(preflight, "meminfo", lambda: {"MemTotal": 125_000_000, "MemAvailable": 40 * 2**20})
    with pytest.raises(preflight.PreflightError, match="must be available"):
        preflight.check_host(floor_kib=6 * 2**20, peak_kib=preflight.load_peak_kib("nemochonk"))


def test_streaming_shard_loader_and_mxfp8_roundtrip(tmp_path, monkeypatch):
    s1, s2 = tmp_path / "consolidated-00001-of-00002.safetensors", tmp_path / "consolidated-00002-of-00002.safetensors"
    t1 = {"a.weight": torch.randn(4, 32, dtype=torch.bfloat16), "b.weight": torch.randn(2, 32, dtype=torch.bfloat16)}
    t2 = {"c.weight": torch.randn(4, 32, dtype=torch.bfloat16)}
    save_file(t1, str(s1)); save_file(t2, str(s2))
    (tmp_path / "params.json").write_text(json.dumps(_synthetic_params()))
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.weight": s1.name, "b.weight": s1.name, "c.weight": s2.name}}))
    events = []
    monkeypatch.setattr(mistral_weights, "drop_page_cache", lambda p: events.append(("drop", Path(p).name)))
    w = mistral_weights.MistralWeights(tmp_path)
    loaded = {k: (events.append(("load", k)) or v) for k, v in w.iter_tensors()}
    assert w.shards() == [s1, s2] and set(loaded) == {"a.weight", "b.weight", "c.weight"}
    assert torch.equal(loaded["a.weight"], t1["a.weight"]) and torch.equal(loaded["c.weight"], t2["c.weight"])
    assert events.index(("load", "b.weight")) < events.index(("drop", s1.name)) < events.index(("load", "c.weight")) < events.index(("drop", s2.name))
    id0 = mistral_weights.snapshot_identity(tmp_path)
    (tmp_path / "params.json").write_text(json.dumps({**_synthetic_params(), "extra": 1}))
    assert mistral_weights.snapshot_identity(tmp_path) != id0

    torch.manual_seed(0)
    wt = torch.randn(16, 64, dtype=torch.bfloat16) * 0.5
    exps = torch.randint(-5, 4, (16, 2), dtype=torch.int32)
    qscale = torch.pow(2.0, exps.float())
    qw, e8 = mistral_weights.quantize_weight_to_mxfp8(wt, qscale)
    assert qw.dtype == torch.float8_e4m3fn and torch.equal(e8, (exps + 127).to(torch.uint8))
    deq = mistral_weights.dequantize_mxfp8_weight(qw, e8)
    assert torch.equal(deq, mistral_weights.dequantize_mxfp8_weight(qw, qscale))
    assert torch.allclose(deq, wt, atol=0.15, rtol=0.15)
    q_ext, _ = mistral_weights.quantize_weight_to_mxfp8(torch.tensor([[1000.0] * 32, [-1000.0] * 32], dtype=torch.bfloat16), torch.ones(2, 1))
    assert float(q_ext[0, 0]) == 448.0 and float(q_ext[1, 0]) == -448.0
    for bad_s, pat in ((torch.tensor([[1.5]]), "powers of 2"), (torch.tensor([[0.0]]), "E8M0")):
        with pytest.raises(ValueError, match=pat):
            mistral_weights.mxfp8_scale_exponents(bad_s)


def test_moe_budget_guarantee_router_guard_and_cpu_fallbacks(monkeypatch):
    def _mk(keep, budget, per_req):
        with engine_config.using(engine_config.current().replace(moe_keep=keep, moe_budget=budget, moe_budget_per_request=per_req)):
            return NemoChonkShortcutMoe(32, 64, 10, 64, 32, enable_budget=True)

    m = _mk(4, 48, 16)
    for rows, steps, want in ((1, 1, 4), (6, 6, 4), (24, 6, 4), (48, 6, 2), (80, 5, 2), (0, 1, 4)):
        assert m.guarantee(rows, steps) == want
    m6 = _mk(6, 128, 24)
    for rows, steps, want in ((7, 7, 6), (12, 6, 6), (20, 5, 6), (40, 5, 6), (64, 4, 4), (160, 4, 2)):
        assert m6.guarantee(rows, steps) == want
    assert (_mk(4, 48, 0).guarantee(6, 6), _mk(4, 48, 0).guarantee(48, 6), _mk(1, 48, 16).guarantee(48, 6), _mk(0, 48, 16).guarantee(24, 6)) == (4, 2, 1, 0)
    for accept, soft, stable in (("off", 0.0, False), ("2:0.5", 0.25, True)):  # kernels follow the numerics setting, not acceptance
        with engine_config.using(engine_config.current().replace(accept_default=accept, accept_soft=soft, stable_numerics=stable)):
            assert NemoChonkShortcutMoe(32, 64, 10, 64, 32).exact is stable and NemoChonkGdp(0, 32, 1, 1, 128, 64).exact is stable

    torch.manual_seed(0)
    for p in (m.gate_weight, m.routed_expert_down_proj, m.routed_expert_up_proj):
        p.data.copy_(torch.randn_like(p))
    x = torch.randn((24, 32), dtype=torch.bfloat16)
    ctx = ForwardContext(mode="verify", kv_pool=None, state_pool=None, positions=None, seq_slots=torch.ones((4,), dtype=torch.int32), verify_steps=6)
    seen = []
    monkeypatch.setattr(moe_mod, "mxfp4_moe", lambda lat, *a, **kw: torch.zeros_like(lat))

    def _r_strict(logits, biases, k, keep, budget, *, routed_scale=3.16, slots=None, steps=1, per_request=0, min_cap=0, strict=False, min_keep=None):
        seen.append((keep, min_keep, budget, strict, logits.dtype))
        return torch.zeros((logits.shape[0], k), dtype=torch.int32), torch.full((logits.shape[0], k), routed_scale / k)

    monkeypatch.setattr(moe_mod, "sigmoid_score_route_budget", _r_strict)
    mm_calls = []
    monkeypatch.setattr(torch, "mm", lambda a, b, *, out_dtype=None: mm_calls.append(1) or F.linear(a.float(), b.t().float()))
    assert m.forward_routed(x, ctx=ctx).shape == x.shape
    assert seen == [(4, 2, 48, True, torch.float32)] and mm_calls == []

    from hibana.kernels.mxfp8 import Mxfp8Linear
    lt, ft = nc_cfg.parse_hybrid_layer_pattern("M-*E")
    small = replace(NEMOCHONK, hidden_size=256, intermediate_size=512, num_layers=len(lt), layer_types=lt, ffn_layer_types=ft,
                    vocab_size=512, num_experts=16, experts_per_token=4, moe_intermediate_size=128, moe_latent_size=128,
                    shared_expert_intermediate_size=128, linear_num_key_heads=2, linear_num_value_heads=2)
    m_cpu = NemoChonk(target=small, device="cpu")
    lin = lambda r, c: Mxfp8Linear(torch.zeros((r, c), dtype=torch.float8_e4m3fn), torch.full((r, c // 32), 127, dtype=torch.uint8))
    for blk in m_cpu.layers:
        if blk.dense_ffn: blk.dense_ffn.w1, blk.dense_ffn.w2 = lin(512, 256), lin(256, 512)
        if blk.shortcut_moe: blk.shortcut_moe.shared_experts.w1, blk.shortcut_moe.shared_experts.w2 = lin(128, 256), lin(256, 128)
        if hasattr(blk.mixer, "wq"):
            a = blk.mixer
            a.wq, a.wk, a.wv, a.wo = lin(a.num_heads * a.head_dim, 256), lin(a.num_kv_heads * a.head_dim, 256), lin(a.num_kv_heads * a.head_dim, 256), lin(256, a.num_heads * a.head_dim)
            a.indexer.wq_b = lin(a.indexer.n_heads * a.indexer.head_dim, 256)
    assert len(dict(m_cpu.linears())) == 9
    assert m_cpu.layers[1].shortcut_moe.forward_routed(torch.empty((0, 256), dtype=torch.bfloat16)).shape == (0, 256)

    torch.manual_seed(123)
    for shape in [(0, 768), (1, 768), (4, 770), (2, 3, 256), (16,), (3, 3072)]:
        for dtype in (torch.bfloat16, torch.float32):
            xr, wr = torch.randn(shape, dtype=dtype), torch.randn((shape[-1],), dtype=dtype)
            yr = rms_norm(xr, wr, eps=1e-5)
            assert yr.dtype == dtype and yr.shape == shape
            if xr.numel() > 0:
                xf = xr.float()
                torch.testing.assert_close(yr, (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * wr.float()).to(dtype), atol=1e-2, rtol=1e-2)


def test_p0_regression_guards_adaptive_batch_grammar_and_workspaces():
    from hibana.cache.ledger import after_plan_bytes, workspace_bytes
    from hibana.engine.depth import AcceptanceDepth, BatchDepth
    from hibana.engine.grammar import Grammars
    from hibana.model.nemochonk import config as nc_cfg

    # 1. AcceptanceDepth with non-bucket adaptive_batch (e.g. 5 on (1,2,4,8)) captures bucket 8 for every adaptive depth.
    sizes = (1, 2, 4, 8)
    pol = AcceptanceDepth(BatchDepth({1: 6, 2: 5, 4: 4, 8: 4}, 6), step_cost=0.10, adaptive_batch=5)
    assert pol.verify_depths == (1, 2, 3, 4, 5, 6)
    for d in (1, 2, 3, 4):
        assert 8 in pol.sizes_for(d, sizes)
    pol3 = AcceptanceDepth(BatchDepth({1: 6, 2: 5, 4: 4}, 6), step_cost=0.10, adaptive_batch=3)
    for d in (1, 2, 3, 4):
        assert 4 in pol3.sizes_for(d, (1, 2, 4))

    # 2. Native-attention target (use_flashinfer=False) reserves 0 FlashInfer workspace bytes.
    assert workspace_bytes(16, NEMOCHONK) == 0
    assert after_plan_bytes(16, NEMOCHONK)["workspaces"] == 0
    assert workspace_bytes(16) > 0

    # 3. blocks_of_sublayers rejects consecutive FFNs consistently with parse_hybrid_layer_pattern.
    with pytest.raises(ValueError):
        nc_cfg.blocks_of_sublayers("M--")

    # 4. Tekken Grammars.tool_call turns missing tool name / bad schema into ValueError (HTTP 400, not 500).
    g = Grammars(vocab=["a", "[TOOL_CALLS]", "[ARGS]"], vocab_size=3, stop_ids=[0], think_end=None,
                 byte_level=False, tool_vocab=["a", "[TOOL_CALLS]", "[ARGS]"])
    with pytest.raises(ValueError, match="function name"):
        g.tool_call([{"type": "function", "function": {"parameters": {"type": "object"}}}], None, True)
    with pytest.raises(ValueError, match="unsupported tool schema"):
        g.tool_call([{"type": "function", "function": {"name": "bad", "parameters": {"type": "bogus_type"}}}], None, True)


def test_load_nemochonk_fails_fast_with_download_hint_without_3bit_checkpoint(tmp_path):
    from hibana.model.nemochonk.model import load_nemochonk

    # Missing HIBANA_W3_CHECKPOINT fails immediately before reading snapshot or allocating GPU memory.
    with engine_config.using(replace(engine_config.current(), w3_decode=True, w3_checkpoint=None)):
        with pytest.raises(ValueError, match="hibana fetch nemochonk --w3-only"):
            load_nemochonk(tmp_path / "nonexistent-snapshot", device="cpu")

    # Pointing at a directory without manifest.json also fails fast with the download hint.
    empty = tmp_path / "empty-w3"
    empty.mkdir()
    with engine_config.using(replace(engine_config.current(), w3_decode=True, w3_checkpoint=str(empty))):
        with pytest.raises(FileNotFoundError, match="hibana fetch nemochonk --w3-only"):
            load_nemochonk(tmp_path / "nonexistent-snapshot", device="cpu")


# --- the 3-bit copies read ahead (HIBANA_W3_READ_AHEAD_GIB): the real attach_calibrated on a stand-in model

_PATTERN = SimpleNamespace(  # a small NemoChonk: GDP and Sparse MQA mixers; MoE, dense and no FFN
    num_layers=5, layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention", "linear_attention"],
    ffn_layer_types=["moe", "moe", "none", "dense", "moe"])
_H, _OUT, _E, _I, _L, _V = 128, 128, 2, 128, 128, 256  # hidden, GDP output, experts, expert hidden, latent, vocab


def _stand_in(target=_PATTERN):
    """What `NemoChonk.attach_calibrated` reads of a model, in `target`'s layer pattern."""
    layers = []
    for i in range(target.num_layers):
        if target.layer_types[i] == "linear_attention":
            m = NemoChonkGdp.__new__(NemoChonkGdp)
            m.conv_dim, m.output_dim, m.hidden_size = 3 * _H - _OUT, _OUT, _H
            m.qkvz_w3 = m.out_w3 = m.qkvz_nf12 = m.out_nf12 = None
        else:
            m = NemoChonkAttention.__new__(NemoChonkAttention)
            m.wqkv = SimpleNamespace(out_features=2 * _H, in_features=_H, w3=None)
            m.wo = SimpleNamespace(out_features=_H, in_features=_H, w3=None)
        moe = (SimpleNamespace(num_experts=_E, moe_intermediate_size=_I, latent_size=_L)
               if target.ffn_layer_types[i] == "moe" else None)
        layers.append(SimpleNamespace(mixer=m, shortcut_moe=moe))
    model = SimpleNamespace(layers=layers, device=torch.device("cpu"), target=target, vocab_size=_V, hidden_size=_H,
                            lm_head_w3=None, lm_head=None, w3_identity=None)
    model._attach_calibrated = types.MethodType(NemoChonk._attach_calibrated, model)
    return model


def _w3_shapes(target=_PATTERN) -> dict[str, tuple[int, int]]:
    """Every copy the stand-in reads, by name: (out_features, in_features); and one it never reads."""
    out = {"output": (_V, _H), "layers.99.experts.w1": (_E * _I, _L)}
    for i in range(target.num_layers):
        if target.layer_types[i] == "linear_attention":
            out[f"layers.{i}.mixer.qkvz"], out[f"layers.{i}.mixer.out"] = (3 * _H, _H), (_H, _OUT)
        else:
            out[f"layers.{i}.mixer.wqkv"], out[f"layers.{i}.mixer.wo"] = (2 * _H, _H), (_H, _H)
        if target.ffn_layer_types[i] == "moe":
            out[f"layers.{i}.experts.w1"], out[f"layers.{i}.experts.w2"] = (_E * _I, _L), (_E * _L, _I)
    return out


def _write_w3(directory: Path, weights: dict[str, tuple[int, int]], revision: str = "r") -> None:
    """A calibrated 3-bit checkpoint as `CalibratedWeights` reads it: manifest.json and one file a weight of random
    planes, scales and row scales."""
    directory.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    entries = {}
    for name, (n, k) in weights.items():
        path = directory / f"{name}.safetensors"
        save_file({"planes": torch.randint(0, 256, (n // 32 * (k // 128) * 3 * 32 * 4 * 4,), dtype=torch.uint8, generator=g)
                   .view(torch.uint32).reshape(n // 32, k // 128, 3, 32, 4),
                   "scales": torch.randint(0, 256, (n // 32, k // 128, 4, 32), dtype=torch.uint8, generator=g),
                   "row_scale": torch.rand(n, generator=g)}, str(path))
        entries[name] = {"file": path.name, "sha256": w3_checkpoint.sha256(path), "out_features": n, "in_features": k,
                         "codebook": "lloyd"}
    (directory / "manifest.json").write_text(json.dumps({"format": w3_checkpoint.FORMAT_VERSION, "target_revision": revision,
                                                         "weights": entries}))


def _attached_bytes(model) -> dict[str, str]:
    """SHA-256 of every attached tensor's bytes, by where it sits."""
    out = {}
    def put(key, t):
        out[key] = hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    matrices = [("output", model.lm_head_w3)]
    for i, blk in enumerate(model.layers):
        m = blk.mixer
        matrices += [(f"{i}.qkvz", getattr(m, "qkvz_w3", None)), (f"{i}.out", getattr(m, "out_w3", None)),
                     (f"{i}.wqkv", getattr(getattr(m, "wqkv", None), "w3", None)),
                     (f"{i}.wo", getattr(getattr(m, "wo", None), "w3", None))]
        if blk.shortcut_moe is not None and getattr(blk.shortcut_moe, "experts_w3", None) is not None:
            for part in ("planes13", "scales13", "row13", "planes2", "scales2", "row2"):
                put(f"{i}.experts.{part}", getattr(blk.shortcut_moe.experts_w3, part))
    for key, weight in matrices:
        for part in ("planes", "scales", "row_scale") if weight is not None else ():
            put(f"{key}.{part}", getattr(weight, part))
    return out


class _RecordedCopies:
    """Stands in for `CalibratedWeights`: records the order the attach reads its copies in."""
    window = None

    def __init__(self, weights):
        self.weights, self.calls, self.identity, self.directory = weights, [], "id", Path("/nowhere")

    def matrix(self, name, out_features, in_features, device):
        self.calls.append(name)
        return w3.W3Weight(torch.zeros(out_features // 32, in_features // 128, 3, 32, 4, dtype=torch.uint32),
                           torch.zeros(out_features // 32, in_features // 128, 4, 32, dtype=torch.uint8),
                           torch.zeros(out_features), out_features, in_features, w3.CODEBOOKS["lloyd"], 0)

    def expert_luts(self, name, experts, device, base=0):
        return None, None

    def end_read_ahead(self):
        return None


@pytest.mark.parametrize("include_lm_head", [False, True])
def test_w3_read_order_is_the_order_nemochonk_attaches_in(monkeypatch, include_lm_head):
    monkeypatch.setattr(w3, "_module", lambda: None)  # the CUDA extension the attach loads at its end
    for target in (_PATTERN, NEMOCHONK):  # and NemoChonk's own 40 blocks
        names = _w3_shapes(target)
        copies = _RecordedCopies(names)
        with engine_config.using(EngineConfig(w3_read_ahead_gib=0.0)):
            NemoChonk.attach_calibrated(_stand_in(target), copies, log=None, include_lm_head=include_lm_head)
        assert copies.calls == w3_read_order(target, names, include_lm_head)
        assert "layers.99.experts.w1" not in copies.calls and ("output" in copies.calls) == include_lm_head


def test_w3_read_ahead_attaches_the_same_bytes_under_its_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(w3, "_module", lambda: None)
    _write_w3(tmp_path / "w3", _w3_shapes())
    sizes = [p.stat().st_size for p in (tmp_path / "w3").glob("*.safetensors")]
    cap = 2 * max(sizes)  # under the files' total: the window has to move
    assert cap < sum(sizes)
    counted, real_take = [], files.Window.take
    def take(window, path, sha256=None):
        counted.append(window.bytes)
        return real_take(window, path, sha256)
    monkeypatch.setattr(files.Window, "take", take)
    attached, lines = {}, []
    for gib in (0.0, cap / 2**30):
        with engine_config.using(EngineConfig(w3_read_ahead_gib=gib)):
            model, copies = _stand_in(), CalibratedWeights(tmp_path / "w3", revision="r")
            NemoChonk.attach_calibrated(model, copies, log=lines.append, include_lm_head=True)
        attached[gib] = _attached_bytes(model)
        assert copies.window is None and files._pending == {}
    assert len(counted) == 17 and max(counted) <= cap  # with the cap on, every file the attach reads came through the window
    assert attached[0.0] == attached[cap / 2**30] and len(attached[0.0]) == 11 * 3 + 3 * 6  # 11 matrices, 3 MoE layers
    assert any(line.startswith("  w3: ") and "files read ahead" in line for line in lines)


def test_a_w3_checksum_mismatch_fails_the_attach_and_forgets_the_reads_ahead(tmp_path, monkeypatch):
    monkeypatch.setattr(w3, "_module", lambda: None)
    _write_w3(tmp_path / "w3", _w3_shapes())
    victim = tmp_path / "w3" / "layers.1.experts.w1.safetensors"
    data = bytearray(victim.read_bytes())
    data[-1] ^= 0xFF  # one bit of the last row scale
    victim.write_bytes(bytes(data))
    with engine_config.using(EngineConfig(w3_read_ahead_gib=1.0)):
        copies = CalibratedWeights(tmp_path / "w3", revision="r")
        with pytest.raises(ValueError, match="checksum mismatch.*layers.1.experts.w1"):
            NemoChonk.attach_calibrated(_stand_in(), copies, log=None, include_lm_head=True)
    assert copies.window is None and files._pending == {}


def test_a_failed_nemochonk_load_forgets_the_w3_reads_it_started(tmp_path, monkeypatch):
    _write_w3(tmp_path / "w3", _w3_shapes(NEMOCHONK), revision=NEMOCHONK.model_revision)
    pending = []
    def check_config(target, snap):  # the first step after the reads start
        pending.append(len(files._pending))
        raise RuntimeError("snapshot unreadable")
    monkeypatch.setattr("hibana.model.nemochonk.model.check_config", check_config)
    cfg = replace(EngineConfig(), w3_decode=True, w3_checkpoint=str(tmp_path / "w3"), w3_read_ahead_gib=1.0)
    with engine_config.using(cfg), pytest.raises(RuntimeError, match="snapshot unreadable"):
        load_nemochonk(tmp_path / "snap", device="cpu")
    assert pending[0] > 0 and files._pending == {}


def test_w3_read_ahead_reads_only_files_inside_the_checkpoint(tmp_path):
    _write_w3(tmp_path / "w3", {"layers.0.mixer.qkvz": (3 * _H, _H)})
    copies = CalibratedWeights(tmp_path / "w3", revision="r")
    copies.weights["layers.0.mixer.qkvz"]["file"] = "../elsewhere.safetensors"
    with pytest.raises(ValueError, match="directly inside the checkpoint"):
        copies.read_ahead(["layers.0.mixer.qkvz"], 1 << 30)
    assert copies.window is None and files._pending == {}


def test_nemochonk_allocates_parameters_directly_on_its_device():
    """Parameters and buffers are allocated on `device` directly rather than on CPU then moved."""
    m = NemoChonk(target=NEMOCHONK, device="meta")
    assert all(p.device.type == "meta" for p in m.parameters())
    assert all(b.device.type == "meta" for b in m.buffers())
