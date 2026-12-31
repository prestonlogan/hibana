"""The v1 NemoChonk engine's CPU side: its boundary, its launcher settings, copied drafts and draft depths."""

from __future__ import annotations

import ast
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hibana import cli, target
from hibana.engine import config
from hibana.engine.sampler import SamplingParams
from hibana.launch import settings
from hibana.v1 import contract, registry
from hibana.v1.models.nemochonk.depth import Depths
from hibana.v1.models.nemochonk.draft.copy import CopyIndex
from hibana.v1.models.nemochonk.target.config import blocks
from hibana.v1.runtime import acceptance

REPO = Path(__file__).resolve().parents[2]
V1 = {"HIBANA_ENGINE": "v1", "HOME": "/tmp", "HIBANA_CONFIG_FILE": "/dev/null"}


def test_the_folder_imports_no_other_model():
    for path in (REPO / "hibana/v1/models/nemochonk").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or "."] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert not name.startswith((".", "hibana.model.", "hibana.proposers")), (path, name)
                assert not name.startswith("hibana.v1.models.") or name.startswith("hibana.v1.models.nemochonk"), (path, name)


def test_the_launcher_resolves_the_engine_without_torch():
    code = ("import sys; from hibana.launch import settings; "
            f"s = settings.resolve('nemochonk', env={V1!r}); "
            "assert s.profile == 'matched' and s.values['HIBANA_SPEC'] == '8' and s.values['HIBANA_SSM_STATE'] == 'fp16_sr'; "
            "assert 'torch' not in sys.modules")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_engine_is_opt_in_and_refuses_what_it_does_not_serve(tmp_path):
    stock = settings.resolve("nemochonk", env={k: v for k, v in V1.items() if k != "HIBANA_ENGINE"})
    assert stock.profile == "fast" and stock.values["HIBANA_VERIFY_STATE"] == "reconstruct"
    for extra, message in (({"HIBANA_SPEC": "3"}, "HIBANA_SPEC=8"), ({"HIBANA_MOE_KEEP": "6"}, "expert sharing"),
                           ({"HIBANA_SSM_STATE": "fp32"}, "FP16"), ({"HIBANA_VERIFY_STATE": "snapshots"}, "reconstruct"),
                           ({"HIBANA_ACCEPT_SOFT": "0.5"}, "accepts exactly"), ({"HIBANA_PROFILE": "exact"}, "only the 'matched'"),
                           ({"HIBANA_NEMOCHONK_REQUANT_DIR": str(tmp_path)}, "gdp5.safetensors")):
        with pytest.raises(ValueError, match=message):
            settings.resolve("nemochonk", env={**V1, **extra})
    with pytest.raises(ValueError, match="matched"):  # the shared engines do not serve it
        settings.resolve("nemochonk", profile="matched", env={k: v for k, v in V1.items() if k != "HIBANA_ENGINE"})
    with pytest.raises(ValueError, match="HIBANA_ENGINE"):
        settings.resolve("qwen4", env=V1)


def test_the_uncensored_checkpoint_is_one_flag_and_takes_its_own_copies(tmp_path, monkeypatch):
    from hibana.launch.run import settings_for
    from hibana.model.nemochonk.config import MODEL_ID, UNCENSORED_ID
    env = {k: v for k, v in V1.items() if k != "HIBANA_ENGINE"}
    for name in [k for k in os.environ if k.startswith("HIBANA_")]:
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    chosen = settings_for(cli.build_parser().parse_args(["serve", "nemochonk", "--uncensored"]))
    assert settings.checkpoint(chosen)[0] == UNCENSORED_ID and chosen.values["HIBANA_ENGINE"] == "v1"
    assert settings.checkpoint(settings.resolve("nemochonk", env=V1))[0] == MODEL_ID
    with config.using(config.EngineConfig(nemochonk_uncensored=True)):
        assert target.get("nemochonk").model_id == UNCENSORED_ID and target.get("qwen4").model_id != UNCENSORED_ID
    with pytest.raises(ValueError, match="NemoChonk's"):
        settings_for(cli.build_parser().parse_args(["serve", "glm54", "--uncensored"]))
    with pytest.raises(ValueError, match="v1 engine"):
        settings.resolve("nemochonk", env={**env, "HIBANA_NEMOCHONK_UNCENSORED": "1"})
    for uncensored in (False, True):
        header = json.dumps({"__metadata__": {"uncensored_model": UNCENSORED_ID} if uncensored else {}}).encode()
        for name in ("gdp5", "mxfp6"):
            (tmp_path / f"{name}.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
        env = {**V1, "HIBANA_NEMOCHONK_REQUANT_DIR": str(tmp_path)}
        settings.resolve("nemochonk", env={**env, "HIBANA_NEMOCHONK_UNCENSORED": str(int(uncensored))})
        with pytest.raises(ValueError, match="other checkpoint"):
            settings.resolve("nemochonk", env={**env, "HIBANA_NEMOCHONK_UNCENSORED": str(int(not uncensored))})


def test_the_registry_finds_the_engine():
    engine = registry.engine("nemochonk")
    assert isinstance(engine, contract.Engine) and issubclass(engine.round, contract.Round)
    for loader in engine.kernels:  # builds.py compiles each in a child process that looks it up by these names
        assert getattr(sys.modules[loader.__module__], loader.__qualname__) is loader


def test_blocks_pair_each_mixer_with_its_feed_forward_layer():
    found = [(b.attention, b.mixer, b.ffn, b.ffn_layer) for b in blocks("M-M*EMEM")]
    assert found == [(False, 0, "dense", 1), (False, 2, "none", None), (True, 3, "moe", 3), (False, 5, "moe", 5), (False, 7, "none", None)]
    with pytest.raises(ValueError):
        blocks("ME-")


def _request(prompt, output=()):
    return SimpleNamespace(prompt_ids=list(prompt), output_ids=list(output))


def test_a_copy_follows_the_latest_earlier_occurrence():
    text = list(range(100, 120))
    index, req = CopyIndex(), _request(text + [1, 2] + text[:6], [106, 107])
    index.read(req)
    assert index.draft(8) == text[8:16]
    req.output_ids += [5]  # the text departs from its earlier self
    index.read(req)
    assert index.draft(8) is None
    short, req = CopyIndex(), _request([7, 8, 9, 10, 11, 12, 13, 14, 1, 7, 8, 9])
    short.read(req)
    assert short.draft(4) is None  # three tokens agree, too few to be worth a round


def test_a_copy_index_reads_a_request_in_pieces_as_in_one():
    rng = random.Random(0)
    text = [rng.randrange(6) for _ in range(600)]
    whole, pieces, req = CopyIndex(), CopyIndex(), _request(text[:300])
    for token in text[300:]:
        pieces.read(req)
        req.output_ids.append(token)
    pieces.read(req)
    whole.read(_request(text))
    assert pieces.draft(8) == whole.draft(8) and pieces.last == whole.last


def test_every_depth_a_round_may_choose_is_captured(monkeypatch):
    copying = {"on": False}
    depths = Depths(16, 8, lambda request, depth: copying["on"])
    captured = depths.verified()
    for copying["on"] in (False, True):
        for batch in range(1, 17):
            for length in (100, 20000):
                depth = depths.choose([SimpleNamespace(context_len=length)] * batch)
                assert any(size >= batch for size in captured[depth])
    assert depths.choose([SimpleNamespace(context_len=20000)]) == 8
    copying["on"] = False
    assert depths.choose([SimpleNamespace(context_len=20000)]) == 2 < depths.choose([SimpleNamespace(context_len=100)])


def test_sampling_from_a_shortlist_is_sampling_from_its_dense_rows():
    vocab, b, k = 500, 3, 2
    generator = torch.Generator().manual_seed(0)
    ids = torch.stack([torch.randperm(vocab, generator=generator)[:20].sort().values for _ in range(b * (k + 1))]).view(b, k + 1, 20)
    logits = torch.randn(ids.shape, generator=generator) * 3
    dense = torch.full((b, k + 1, vocab), float("-inf")).scatter_(-1, ids, logits)
    ids, logits = torch.nn.functional.pad(ids, (0, 1), value=vocab), torch.nn.functional.pad(logits, (0, 1), value=float("-inf"))
    support = torch.stack([torch.randperm(vocab, generator=generator)[:8] for _ in range(b * k)]).view(b, k, 8)
    support[:, :, :4] = ids[:, :k, 3:7]  # some of the drafter's candidates are the target's, some are not
    q = torch.rand(support.shape, generator=generator)
    q /= q.sum(-1, keepdim=True)
    for column in range(8):
        proposal = SimpleNamespace(tokens=support[:, :, column], probabilities=q, support=support)
        decisions = []
        for rows in ((dense,), (logits, ids)):
            reqs = [SimpleNamespace(rng_seed=i, spec_rounds=0, generator=torch.Generator().manual_seed(i), params=p)
                    for i, p in enumerate((SamplingParams(temperature=0.7, top_k=10), SamplingParams(temperature=1.0, top_p=0.9), SamplingParams(temperature=0.0)))]
            decisions.append(acceptance.decide_sampled(reqs, proposal, *rows))
        assert decisions[0] == decisions[1]
