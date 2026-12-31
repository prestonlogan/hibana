"""kernels/builds.py: the extensions a target uses compile in child processes while the weights load, the server
loading each at its first use as before; `wait` returns once they are done. kernels/jit.py: a build lock no process
holds is removed, any other is left for torch to wait on."""
import errno
import fcntl
import os
import subprocess
import sys
import textwrap
import time

import pytest

from hibana import target as targets
from hibana.engine.config import EngineConfig
from hibana.kernels import builds, jit


def test_a_child_builds_each_needed_extension_without_loading_it_in_the_server(tmp_path, monkeypatch):
    """The child calls the loader (torch builds and caches the extension there); the server's own cache stays empty,
    so it loads the module at first use as before, after the pool plan."""
    (tmp_path / "fake_ext.py").write_text(textwrap.dedent(f"""
        import functools, os, time
        @functools.cache
        def module():
            time.sleep(0.3)
            open({str(tmp_path / "built")!r}, "w").write(str(os.getpid()))
            return object()
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    import fake_ext
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [fake_ext.module])
    started = time.monotonic()
    builds.start(None, EngineConfig(cuda_arch="12.1a"))
    assert time.monotonic() - started < 0.2  # the caller goes on loading weights
    builds.wait()
    assert int((tmp_path / "built").read_text()) != os.getpid()
    assert fake_ext.module.cache_info().currsize == 0


def test_children_run_in_their_own_session(monkeypatch):
    """A Ctrl-C or stop of the server's process group must not kill a build mid-way (torch's lock file would stay)."""
    calls = []
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "11.0a")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    from hibana.kernels import w3
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [w3._module])
    builds.start(None, EngineConfig(cuda_arch="12.0"))
    builds.wait()
    (cmd, kw), = calls
    assert cmd[0] == sys.executable and cmd[-2:] == ["hibana.kernels.w3", "_module"] and kw["start_new_session"]
    assert kw["env"]["HIBANA_CUDA_ARCH"] == "12.0" and "TORCH_CUDA_ARCH_LIST" not in kw["env"]


def test_build_tag_handles_unset_and_empty_arch_list(monkeypatch):
    from hibana.hardware import gb10
    monkeypatch.setattr(gb10, "build_arch", lambda: "11.0a")
    for initial in (None, ""):
        monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
        if initial is not None:
            monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", initial)
        assert gb10.build_tag() == "sm110a" and os.environ["TORCH_CUDA_ARCH_LIST"] == "11.0a"
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "12.1a")
    assert gb10.build_tag() == "sm121a"


@pytest.mark.parametrize("arch, built", [("12.1a", 3), ("11.0a", 1)])
def test_only_sm120_builds_the_block_scaled_mma_kernels(monkeypatch, arch, built):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd[-2]))
    from hibana.kernels import nemotron_moe, nvfp4_moe, w3
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [w3._module, nvfp4_moe._module, nemotron_moe._module])
    builds.start(None, EngineConfig(cuda_arch=arch))
    builds.wait()
    assert len(calls) == built and "hibana.kernels.w3" in calls


def test_wait_logs_only_a_wait_worth_noting(monkeypatch):
    lines = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: time.sleep(0.6))
    from hibana.kernels import w3
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [w3._module])
    builds.start(None, EngineConfig(cuda_arch="12.1a"))
    assert builds.wait(lines.append) > 0.5 and lines and "hibana.kernels.w3" in lines[0]
    assert builds.wait(lines.append) < 0.5 and len(lines) == 1  # nothing left: no line


def test_each_target_builds_what_its_settings_use():
    def names(target, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get(target), cfg)}
    assert names("inkling") == {"hibana.kernels.inkling._module"}
    assert names("inkling", HIBANA_INKLING_TRUNK="nf12") == {"hibana.kernels.inkling._module", "hibana.kernels.nf12._module"}
    assert "hibana.kernels.nf12._module" in names("nemochonk", HIBANA_NEMOCHONK_TRUNK="nf12")
    assert "hibana.kernels.inkling._module" not in names("nemochonk", HIBANA_NEMOCHONK_TRUNK="nf12")
    assert "hibana.kernels.w3._module" in names("inkling", HIBANA_W3_DECODE=1)
    assert "hibana.kernels.kv_copy.module" in names("qwen38", HIBANA_SSD=1)
    assert "hibana.kernels.kv_copy.module" not in names("qwen38")
    assert "hibana.kernels.nemotron_moe._module" in names("nemotron")
    nvfp4 = "hibana.kernels.nvfp4_moe._module"
    assert nvfp4 in names("flashnext") and nvfp4 in names("qwen4", HIBANA_W3_DECODE=1)  # Qwen4: no 3-bit experts
    assert nvfp4 not in names("flashnext", HIBANA_W3_DECODE=1)  # the 3-bit experts


def test_flashnext_builds_by_trunk_and_spark_count():
    def names(tp=1, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get("flashnext"), cfg, tp)}
    gemv = {"hibana.kernels.inkling._module", "hibana.kernels.fp8_gemv_cuda._module"}
    assert gemv | {"hibana.model.flashnext.ple._native"} <= names()
    assert not gemv & names(HIBANA_FLASHNEXT_TRUNK="bf16")  # TrunkLinear in BF16
    nvfp4 = "hibana.kernels.nvfp4_tc._module"
    assert {nvfp4} | gemv <= names(HIBANA_FLASHNEXT_TRUNK="nvfp4") and nvfp4 not in names()  # the small matrices stay FP8
    assert "hibana.model.flashnext.ple._native" not in names(tp=2)  # two Sparks keep the PLE table on the device
    assert "hibana.model.flashnext.ple._native" in names(tp=2, HIBANA_PLE_RESIDENT=0)


def test_speculation_decides_the_draft_kernels():
    def names(target, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get(target), cfg)}
    w3, gdn = "hibana.kernels.w3._module", "hibana.kernels.gdn_verify.module"
    # the 3-bit kernels: the 3-bit decode, or a 2/3-bit draft head, which only the MTP proposer drafts through
    assert w3 in names("nemotron", HIBANA_SPEC=3, HIBANA_PROPOSER="mtp", HIBANA_DRAFT_HEAD="w2")
    assert w3 not in names("nemotron", HIBANA_SPEC=0, HIBANA_PROPOSER="mtp", HIBANA_DRAFT_HEAD="w2")
    assert w3 not in names("flashnext", HIBANA_SPEC=9, HIBANA_PROPOSER="dflash2", HIBANA_DRAFT_HEAD="w2")
    assert w3 in names("qwen38", HIBANA_SPEC=0, HIBANA_W3_DECODE=1)
    # the 27B's FP32 recurrent-state verify kernel: only when the server speculates (a tool leaves HIBANA_SPEC unset)
    assert gdn in names("qwen38", HIBANA_SPEC=15)
    assert gdn not in names("qwen38", HIBANA_SPEC=0) and gdn not in names("qwen38")
    assert gdn not in names("qwen38", HIBANA_SPEC=15, HIBANA_SSM_STATE="int8")
    assert "hibana.kernels.verify_attn_cuda.module" in names("qwen38", HIBANA_KV_FORMAT="nvfp4")
    assert "hibana.kernels.verify_attn_cuda.module" not in names("qwen38", HIBANA_KV_FORMAT="nvfp4", HIBANA_VERIFY_ATTENTION="fa2")


def test_a_build_lock_is_removed_only_when_no_process_holds_it(tmp_path):
    lock = tmp_path / "lock"
    lock.touch()
    assert jit._remove_unheld_lock(lock) == 0 and not lock.exists()  # a killed build's lock
    lock.touch()
    holder = subprocess.Popen([sys.executable, "-c", f"f = open({str(lock)!r}); print(flush=True); input()"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        holder.stdout.readline()  # it has the lock open, as a live build does
        assert jit._remove_unheld_lock(lock) == jit._BUSY and lock.exists()
    finally:
        holder.kill()
        holder.wait()


def test_a_build_lock_it_cannot_check_is_kept(tmp_path, monkeypatch):
    """A swapped lock and a refused lease (another user's lock, a filesystem without leases) are left for torch."""
    lock = tmp_path / "lock"
    lock.touch()
    lease = fcntl.fcntl

    def swap(fd, *args):
        lock.unlink()
        lock.touch()  # another build took the lock between the open and the check
        return lease(fd, *args)

    monkeypatch.setattr(jit.fcntl, "fcntl", swap)
    assert jit._remove_unheld_lock(lock) == jit._BUSY and lock.exists()

    def refused(fd, *args):
        raise OSError(errno.EACCES, "lease refused")

    monkeypatch.setattr(jit.fcntl, "fcntl", refused)
    assert jit._remove_unheld_lock(lock) == jit._UNVERIFIED and lock.exists()


def test_jit_load_creates_missing_build_directory(tmp_path, monkeypatch):
    import torch.utils.cpp_extension as cpp_ext

    called = {}

    def fake_load(**kw):
        called.update(kw)
        return "ok"

    monkeypatch.setattr(cpp_ext, "load", fake_load)
    missing = tmp_path / "new_dir" / "ext"
    assert jit.load("ext", ["a.cu"], build_directory=str(missing), verbose=False) == "ok"
    assert missing.is_dir() and called["build_directory"] == str(missing)


def test_all_jit_loaders_route_through_kernels_jit():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "hibana"
    direct = []
    for path in sorted(root.rglob("*.py")):
        if path.relative_to(root) == Path("kernels/jit.py"):
            continue
        if "from torch.utils.cpp_extension import load" in path.read_text():
            direct.append(str(path.relative_to(root)))
    assert direct == [], f"route torch.utils.cpp_extension.load through hibana.kernels.jit: {direct}"
