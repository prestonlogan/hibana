"""Whole-file weight reads (`weights/files.py`): the views equal what safetensors loads, a recorded checksum is
checked, a window of reads ahead stays under its byte cap, and the NVFP4 experts built from whole files equal the
per-tensor stacks they replace."""
import hashlib
import json
import random

import pytest
import torch
from safetensors.torch import load_file, save_file

from hibana.model.flashnext.moe import load_nvfp4_experts
from hibana.weights import files
from hibana.weights.safetensors import SnapshotWeights


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(3, 5, generator=g), "b": torch.randint(0, 255, (7,), generator=g, dtype=torch.uint8),
            "c": torch.randn(4, 2, generator=g).to(torch.bfloat16), "d": torch.tensor(2.5),
            "e": torch.randn(2, 8, generator=g).to(torch.float8_e4m3fn)}


def test_views_equal_what_safetensors_loads(tmp_path):
    path = tmp_path / "x.safetensors"
    save_file(_tensors(), str(path))
    data = files.read(path)
    raw = files.as_tensor(data)
    got = {name: files.tensor(raw, entry) for name, entry in files.layout(data).items()}
    want = load_file(str(path))
    assert got.keys() == want.keys()
    for name in want:
        assert got[name].dtype == want[name].dtype and got[name].shape == want[name].shape
        assert torch.equal(got[name].reshape(-1).view(torch.uint8), want[name].reshape(-1).view(torch.uint8))


def test_checksum_is_checked_ahead_and_on_the_spot(tmp_path):
    path = tmp_path / "x.safetensors"
    save_file(_tensors(), str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert files.read(path, digest) == path.read_bytes()
    with pytest.raises(ValueError, match="checksum"):
        files.read(path, "0" * 64)
    files.ahead(path, "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        files.take(path)
    files.ahead(path, digest)
    assert files.take(path) == path.read_bytes()
    files.ahead(path)
    files.discard()
    assert files.take(path, digest) == path.read_bytes()  # read again on the spot
    window = files.Window([(path, "0" * 64)], 1 << 20)  # a window checks as `take` does
    window.fill()
    with pytest.raises(ValueError, match="checksum"):
        window.take(path, "0" * 64)
    window.close()


def test_a_read_buffer_outlives_its_view_while_a_tensor_holds_it(tmp_path):
    """The bytes are a private anonymous mapping, unmapped when the last reference goes: a tensor made from them keeps
    them mapped after the read's own view is dropped. An empty file needs no mapping (mmap refuses size 0)."""
    path = tmp_path / "x.bin"
    path.write_bytes(bytes(range(256)) * 1000)
    data = files.read(path)
    raw = files.as_tensor(data)
    del data
    assert bytes(raw[:256].tolist()) == bytes(range(256)) and raw.numel() == 256_000
    (tmp_path / "empty").write_bytes(b"")
    empty = files.read(tmp_path / "empty")
    assert empty == b"" and files.as_tensor(empty).numel() == 0


class _Started:
    """Records every read a window starts (`files.ahead`) and which are still out, so the bytes really in flight can
    be counted apart from the window's own count."""

    def __init__(self, monkeypatch, sizes):
        self.sizes, self.paths, self.out, self.worst = sizes, [], set(), 0
        real = files.ahead

        def ahead(path, sha256=None):
            self.paths.append(path)
            self.out.add(path)
            self.worst = max(self.worst, sum(self.sizes[p] for p in self.out))
            real(path, sha256)

        monkeypatch.setattr(files, "ahead", ahead)


@pytest.mark.parametrize("seed", range(6))
def test_a_window_never_holds_more_than_its_cap_and_reads_in_take_order(tmp_path, monkeypatch, seed):
    rng = random.Random(seed)
    plan, sizes, content = [], {}, {}
    for i in range(30):
        path = tmp_path / f"f{i:02d}"
        content[path] = rng.randbytes(rng.randint(1, 100))
        path.write_bytes(content[path])
        plan.append((path, hashlib.sha256(content[path]).hexdigest()))
        sizes[path] = len(content[path])
    cap = rng.randint(100, 400)  # every file fits alone
    started = _Started(monkeypatch, sizes)
    window = files.Window(plan, cap)
    window.fill()
    previous = None
    for path, digest in plan:
        started.out.discard(previous)  # the caller is done with a file when it takes the next one
        assert window.take(path, digest) == content[path] and window.bytes <= cap and started.worst <= cap
        previous = path
    order = [p for p, _ in plan]
    assert [order.index(p) for p in started.paths] == sorted(order.index(p) for p in started.paths)
    if cap >= 2 * max(sizes.values()):  # room for the file in use and the next: every read starts ahead
        assert started.paths == order
    assert window.peak <= cap and window.taken == 30 and not (window.skipped or window.unplanned)
    window.close()
    assert window.bytes == 0 and files._pending == {}


def test_a_window_starts_a_file_larger_than_its_cap_alone(tmp_path, monkeypatch):
    plan, sizes = [], {}
    for i, n in enumerate((40, 40, 300, 40)):
        path = tmp_path / f"f{i}"
        path.write_bytes(b"x" * n)
        plan.append((path, None))
        sizes[path] = n
    started = _Started(monkeypatch, sizes)
    window = files.Window(plan, 100)
    window.fill()
    assert started.paths == [plan[0][0], plan[1][0]]  # the large one waits
    window.take(plan[0][0])
    window.take(plan[1][0])  # 40 still counted (the file in use): the large one does not fit beside it
    assert started.paths == [plan[0][0], plan[1][0]]
    window.take(plan[2][0])  # nothing else counted: read on the spot, alone
    assert window.peak == window.bytes == 300
    window.take(plan[3][0])
    window.close()
    assert files._pending == {}


def test_a_window_reads_takes_out_of_order_on_the_spot_and_forgets_what_they_pass(tmp_path):
    plan = []
    for i in range(6):
        path = tmp_path / f"f{i}"
        path.write_bytes(bytes([i]) * 10)
        plan.append((path, None))
    window = files.Window(plan, 25)
    window.fill()
    assert window.take(plan[2][0]) == bytes([2]) * 10 and window.skipped == 2 and window.bytes <= 25
    (tmp_path / "other").write_bytes(b"o" * 7)
    assert window.take(tmp_path / "other") == b"o" * 7 and window.unplanned == 1
    assert window.take(plan[3][0]) == bytes([3]) * 10
    window.close()
    assert window.skipped == 4 and files._pending == {}


def test_calibrated_read_ahead_accepts_a_generator(tmp_path):
    from hibana.weights.w3_checkpoint import CalibratedWeights, FORMAT_VERSION

    data = b"payload" * 8
    (tmp_path / "a.safetensors").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({
        "format": FORMAT_VERSION, "target_revision": "rev",
        "weights": {"a": {"file": "a.safetensors", "sha256": digest}},
    }))
    cw = CalibratedWeights(tmp_path, revision="rev")
    win = cw.read_ahead((n for n in ("a",)), 1 << 20)
    try:
        assert win.take(tmp_path / "a.safetensors", digest) == data and win.taken == 1 and win.unplanned == 0
    finally:
        cw.end_read_ahead()
    assert files._pending == {}


def _experts_snapshot(tmp_path, experts=3, rows=4, cols=8):
    g = torch.Generator().manual_seed(1)
    prefix = "model.language_model.layers.0.mlp"
    shards = {}
    for e in range(experts):
        part = shards.setdefault(f"layer-00000-experts-{e // 2}.safetensors", {})
        for proj in ("gate_proj", "up_proj", "down_proj"):
            p = f"{prefix}.experts.{e}.{proj}"
            part[f"{p}.weight"] = torch.randint(0, 255, (rows, cols // 2), generator=g, dtype=torch.uint8)
            part[f"{p}.weight_scale"] = torch.rand(rows, cols // 16 or 1, generator=g).to(torch.float8_e4m3fn)
            part[f"{p}.weight_scale_2"] = torch.tensor(0.5 + e)
            part[f"{p}.input_scale"] = torch.rand((), generator=g)
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(tmp_path / shard))
        weight_map.update(dict.fromkeys(tensors, shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return prefix


def _per_tensor_reference(w, prefix, experts, rows, cols):
    """The loader as it was: one tensor at a time, stacked on the host."""
    p = f"{prefix}.experts"
    out = {k: [] for k in ("w13", "w2", "s13", "s2", "scale2_13", "scale2_2", "in13", "in2")}
    for e in range(experts):
        g, u, d = (f"{p}.{e}.gate_proj", f"{p}.{e}.up_proj", f"{p}.{e}.down_proj")
        out["w13"].append(torch.cat([rows(w.get(f"{u}.weight")), rows(w.get(f"{g}.weight"))], dim=0))
        out["w2"].append(cols(w.get(f"{d}.weight")))
        out["s13"].append(torch.cat([rows(w.get(f"{u}.weight_scale")), rows(w.get(f"{g}.weight_scale"))], dim=0))
        out["s2"].append(cols(w.get(f"{d}.weight_scale")))
        out["scale2_13"].append(w.get(f"{g}.weight_scale_2").float().reshape(()))
        out["scale2_2"].append(w.get(f"{d}.weight_scale_2").float().reshape(()))
        out["in13"].append(torch.maximum(w.get(f"{g}.input_scale").float().reshape(()), w.get(f"{u}.input_scale").float().reshape(())))
        out["in2"].append(w.get(f"{d}.input_scale").float().reshape(()))
    return {k: torch.stack(v) for k, v in out.items()}


@pytest.mark.parametrize("split", [False, True])
def test_whole_file_experts_equal_the_per_tensor_stacks(tmp_path, split):
    prefix = _experts_snapshot(tmp_path)
    rows = (lambda t: t[: t.shape[0] // 2]) if split else (lambda t: t)
    cols = (lambda t: t[:, : t.shape[1] // 2]) if split else (lambda t: t)
    w = SnapshotWeights(tmp_path)
    want = _per_tensor_reference(w, prefix, 3, rows, cols)
    w.ahead([f"{prefix}.experts.0.gate_proj.weight"])
    got = load_nvfp4_experts(w, prefix, 3, "cpu", rows, cols)
    assert got.keys() == want.keys()
    for k in want:
        assert got[k].dtype == want[k].dtype and got[k].shape == want[k].shape, k
        assert torch.equal(got[k].reshape(-1).view(torch.uint8), want[k].reshape(-1).view(torch.uint8)), k
