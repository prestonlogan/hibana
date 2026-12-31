"""Fetching a target's published calibrated 3-bit copies on first serve (weights/w3_checkpoint.fetch)."""
import json
import os
import sys
import types
from dataclasses import replace

import pytest

from hibana.target import FLASHNEXT, NEMOCHONK, QWEN38
from hibana.weights import w3_checkpoint


def publish(directory, target, corrupt=False):
    """A checkpoint as the Hub serves it: manifest.json and one file per weight."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "a.safetensors").write_bytes(b"weights")
    digest = w3_checkpoint.sha256(directory / "a.safetensors")
    if corrupt:
        (directory / "a.safetensors").write_bytes(b"tampered")
    manifest = {"format": w3_checkpoint.FORMAT_VERSION, "target": target.name, "target_revision": target.model_revision,
                "weights": {"layers.0.mixer.qkv": {"file": "a.safetensors", "sha256": digest}}}
    (directory / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def hub(monkeypatch):
    """A stand-in huggingface_hub whose snapshot_download publishes into local_dir and records the call."""
    calls = []
    state = {"corrupt": False}

    def snapshot_download(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision))
        publish(local_dir, FLASHNEXT, state["corrupt"])

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    return calls, state


def test_fetch_downloads_the_pinned_revision_and_links_current(tmp_path, hub):
    calls, _ = hub
    dest = w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=lambda *_: None)
    assert calls == [(FLASHNEXT.w3_repo, FLASHNEXT.w3_revision)]
    assert dest == tmp_path / f"flashnext-{FLASHNEXT.w3_revision[:12]}"
    current = tmp_path / "flashnext-current"
    assert current.is_symlink() and current.resolve() == dest.resolve()
    assert w3_checkpoint.CalibratedWeights(current, revision=FLASHNEXT.model_revision).weights
    w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=lambda *_: None)
    assert len(calls) == 1  # a finished download is not fetched again


def test_fetch_keeps_a_local_calibration_and_says_how_to_switch(tmp_path, hub):
    calls, _ = hub
    local = tmp_path / "20260929-flashnext-gptq"
    publish(local, FLASHNEXT)
    (tmp_path / "flashnext-current").symlink_to(local.name)
    notes = []
    assert w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=notes.append) == local.resolve()
    assert (tmp_path / "flashnext-current").resolve() == local.resolve() and calls == []  # nothing downloaded
    assert len(notes) == 1 and "local calibration" in notes[0] and "--switch" in notes[0]
    dest = w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=lambda *_: None, switch=True)
    assert (tmp_path / "flashnext-current").resolve() == dest.resolve() and local.is_dir()  # the local copy is kept


def test_fetch_moves_current_off_an_earlier_fetched_revision(tmp_path, hub):
    """A new pinned Flash-Next checkpoint: machines with the old one linked must follow the pin."""
    calls, _ = hub
    old = tmp_path / w3_checkpoint.fetched_name(FLASHNEXT, "970cbfc0cbc174d2f59d902eb4af0af07ece1564")
    publish(old, FLASHNEXT)
    (tmp_path / "flashnext-current").symlink_to(old.name)
    notes = []
    dest = w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=notes.append)
    assert calls == [(FLASHNEXT.w3_repo, FLASHNEXT.w3_revision)]
    assert (tmp_path / "flashnext-current").resolve() == dest.resolve() and old.is_dir()
    assert any(old.name in n and dest.name in n for n in notes)
    assert not (tmp_path / ".flashnext-current.tmp").exists()


def test_fetch_replaces_a_dangling_link(tmp_path, hub):
    (tmp_path / "flashnext-current").symlink_to("gone")
    dest = w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=lambda *_: None)
    assert (tmp_path / "flashnext-current").resolve() == dest.resolve()


def test_fetched_names_are_told_from_local_calibrations():
    assert w3_checkpoint.is_fetched(FLASHNEXT, w3_checkpoint.fetched_name(FLASHNEXT, FLASHNEXT.w3_revision))
    for name in ("20260929-flashnext-gptq", "flashnext-current", "qwen38-694e2790772b", "flashnext-694e2790772"):
        assert not w3_checkpoint.is_fetched(FLASHNEXT, name)


def test_fetch_rejects_a_corrupt_download_and_links_nothing(tmp_path, hub):
    _, state = hub
    state["corrupt"] = True
    with pytest.raises(ValueError, match="checksum"):
        w3_checkpoint.fetch(FLASHNEXT, tmp_path, log=lambda *_: None)
    assert not (tmp_path / "flashnext-current").exists()
    assert not (tmp_path / f"flashnext-{FLASHNEXT.w3_revision[:12]}").exists()


def test_fetch_rejects_a_checkpoint_for_another_revision(tmp_path, hub):
    with pytest.raises(ValueError, match="target revision"):
        w3_checkpoint.fetch(replace(FLASHNEXT, model_revision="0" * 40), tmp_path, log=lambda *_: None)


def test_a_target_without_a_published_checkpoint_says_so(tmp_path):
    with pytest.raises(LookupError, match="calibrate"):
        w3_checkpoint.fetch(replace(QWEN38, w3_repo=None, w3_revision=None), tmp_path)


@pytest.mark.parametrize("target", [QWEN38, FLASHNEXT, NEMOCHONK])
def test_both_targets_pin_their_checkpoint_by_revision(target):
    assert target.w3_repo and len(target.w3_revision) == 40


@pytest.mark.parametrize("pin", ["", "detected", "0" * 64])
def test_fetch_auto_imports_portable_nemochonk_container(tmp_path, monkeypatch, pin):
    import hashlib
    import torch
    from safetensors.torch import save_file
    from hibana.kernels import w3
    from hibana.weights import nemochonk_w3_import

    def _pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
        return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)

    def _entry(prefix: str, codes: torch.Tensor) -> dict[str, torch.Tensor]:
        shape = codes.shape
        return {
            f"{prefix}.w3_codes": _pack_nibbles(codes),
            f"{prefix}.w3_scale": torch.full((*shape[:-1], shape[-1] // 32), 0.5, dtype=torch.float8_e4m3fn),
            f"{prefix}.w3_row_scale": torch.full(shape[:-1], 0.25, dtype=torch.float32),
        }

    def _make_expert_codes(tags: str, n: int, k: int) -> torch.Tensor:
        rows = []
        for ch in tags:
            # lloyd: equal c1/c6 (r61=1.0); zero8: asymmetric c6/c1=2.0
            pat = [1, 6, 2, 5] if ch == "L" else [1, 6, 6, 4]
            rows.append(torch.tensor(pat, dtype=torch.uint8).repeat((n * k) // len(pat)).reshape(n, k))
        return torch.stack(rows, dim=0)

    calls = []

    def snapshot_download(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision))
        local_dir.mkdir(parents=True, exist_ok=True)
        # Block 0 = sublayer 0 (GDP); Block 3 = sublayer 5 (Attn + MoE)
        b0 = {}
        for part, n in (("wq", 32), ("wk", 32), ("wv", 32), ("wo_gate", 32), ("wo", 128)):
            b0.update(_entry(f"layers.0.attention.{part}", torch.randint(0, 8, (n, 128), dtype=torch.uint8)))
        save_file(b0, str(local_dir / "w3-b00.safetensors"))

        b3 = {}
        for part, n in (("wq", 64), ("wk", 32), ("wv", 32), ("wo", 128)):
            b3.update(_entry(f"layers.5.attention.{part}", torch.randint(0, 8, (n, 128), dtype=torch.uint8)))
        b3.update(_entry("layers.5.experts.w1", _make_expert_codes("LZLZ", 128, 128)))
        b3.update(_entry("layers.5.experts.w2", _make_expert_codes("ZZZZ", 128, 128)))
        save_file(b3, str(local_dir / "w3-b03.safetensors"))

        head = _entry("output", torch.randint(0, 8, (128, 128), dtype=torch.uint8))
        save_file(head, str(local_dir / "w3-head.safetensors"))

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # the import packs on the GPU when there is one
    detected = hashlib.sha256(b"layers.3.experts.w1=LZLZ\nlayers.3.experts.w2=ZZZZ").hexdigest()
    monkeypatch.setattr(nemochonk_w3_import, "W3_EXPERT_CODEBOOKS_SHA256", detected if pin == "detected" else pin)
    notes = []
    if pin == "0" * 64:  # another guess than the pinned one: nothing is linked
        with pytest.raises(ValueError, match=f"hash to {detected}, not the pinned"):
            w3_checkpoint.fetch(NEMOCHONK, tmp_path, log=notes.append)
        assert not (tmp_path / "nemochonk-current").exists()
        assert not (tmp_path / f"nemochonk-{NEMOCHONK.w3_revision[:12]}").exists()
        assert not list(tmp_path.glob("*.packed*")) and list(tmp_path.glob("*.partial"))  # the download is kept
        return
    dest = w3_checkpoint.fetch(NEMOCHONK, tmp_path, log=notes.append)
    assert any("WARNING" in n and detected in n for n in notes) == (pin == "")
    assert calls == [(NEMOCHONK.w3_repo, NEMOCHONK.w3_revision)]
    assert dest == tmp_path / f"nemochonk-{NEMOCHONK.w3_revision[:12]}"
    assert (tmp_path / "nemochonk-current").resolve() == dest.resolve()
    assert not (tmp_path / f"{dest.name}.partial").exists()
    assert not (tmp_path / f"{dest.name}.packed").exists()

    cal = w3_checkpoint.CalibratedWeights(dest, revision=NEMOCHONK.model_revision)
    assert set(cal.weights) == {
        "layers.0.mixer.qkvz", "layers.0.mixer.out",
        "layers.3.mixer.wqkv", "layers.3.mixer.wo",
        "layers.3.experts.w1", "layers.3.experts.w2",
        "output",
    }
    assert cal.weights["layers.3.experts.w1"]["expert_codebooks"] == "LZLZ"
    assert "expert_codebooks" not in cal.weights["layers.3.experts.w2"]
    assert tuple(cal.weights["layers.3.experts.w2"]["codebook"]) == w3.CODEBOOKS["zero8"]
    luts, cbs = cal.expert_luts("layers.3.experts.w1", 4, torch.device("cpu"))
    assert luts.tolist() == [w3.lut_of(w3.CODEBOOKS[k]) for k in ("lloyd", "zero8", "lloyd", "zero8")]
    assert cbs == tuple(w3.CODEBOOKS[k] for k in ("lloyd", "zero8", "lloyd", "zero8"))
    assert cal.expert_luts("layers.3.experts.w2", 4, torch.device("cpu")) == (None, None)

    # Second fetch is a no-op
    w3_checkpoint.fetch(NEMOCHONK, tmp_path, log=lambda *_: None)
    assert len(calls) == 1


def test_a_portable_import_stages_apart_from_other_fetches(tmp_path, monkeypatch):
    from hibana.weights import nemochonk_w3_import
    dest = tmp_path / w3_checkpoint.fetched_name(NEMOCHONK, NEMOCHONK.w3_revision)
    stale = [tmp_path / f"{dest.name}.packed", tmp_path / f"{dest.name}.packed-{2**31 - 1}"]  # no process owns these
    running = tmp_path / f"{dest.name}.packed-{os.getppid()}"
    for directory in (*stale, running):
        directory.mkdir()
    staged = []

    def snapshot_download(repo_id, revision, local_dir, allow_patterns):
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "w3-b00.safetensors").write_bytes(b"")

    def import_container(source, output, **kwargs):
        staged.append(output)
        publish(output, NEMOCHONK)
        publish(dest, NEMOCHONK)  # another fetch renames its import first

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(nemochonk_w3_import, "import_container", import_container)
    assert w3_checkpoint.fetch(NEMOCHONK, tmp_path, log=lambda *_: None) == dest
    assert staged == [tmp_path / f"{dest.name}.packed-{os.getpid()}"] and not staged[0].exists()
    assert not any(directory.exists() for directory in stale) and running.is_dir()
    assert (tmp_path / f"{dest.name}.partial").is_dir()  # the running import still reads the download


def test_w3_checkpoint_cli_defaults_root_to_results_w3_checkpoints(tmp_path):
    """`python -m hibana.weights.w3_checkpoint fetch --target nemochonk` defaults `--root` to `$HIBANA_RESULTS/w3-checkpoints`."""
    import subprocess
    from pathlib import Path
    root = tmp_path / "results" / "w3-checkpoints"
    dest = root / w3_checkpoint.fetched_name(NEMOCHONK, NEMOCHONK.w3_revision)
    publish(dest, NEMOCHONK)
    (root / "nemochonk-current").symlink_to(dest.name)
    env = {**os.environ, "HIBANA_RESULTS": str(tmp_path / "results"), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")}
    r = subprocess.run([sys.executable, "-m", "hibana.weights.w3_checkpoint", "fetch", "--target", "nemochonk"],
                       env=env, capture_output=True, text=True, check=True)
    assert Path(r.stdout.strip()).resolve() == dest.resolve()
