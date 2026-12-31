"""First-use kernel builds, started while the weights load.

The CUDA extensions under `kernels/csrc` build on their first use (`torch.utils.cpp_extension.load`, named by a hash
of their sources), so the first start after a source change, or on an empty TORCH_EXTENSIONS_DIR, compiles them one
after another behind the weight load. `start` compiles the ones the served target will use in child processes, in
parallel and during the load; the server then loads each at its first use as before, finding it built (or waiting on
torch's lock file for a build still running). A child, not a thread of the server: loading the 27B's three modules
takes 0.9 GiB, which the pool plan would count as gone beside the first-use allowance it already keeps for them; and
a child in its own session finishes its build when the server is stopped, where a killed build leaves the lock behind.
So a server (or a tool calling `target.load_model`) that exits before `wait` leaves its children to finish their builds
in the background: the next start finds them built. A child compiles for the server's own HIBANA_CUDA_ARCH, which it
is given whatever its environment says (the build directory is keyed by the sources and arch).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

_builds: list[threading.Thread] = []


def load_cuda_extension(prefix: str, src: Path, *, extra_cuda_cflags: list[str] | None = None):
    """Build (or load cached) JIT CUDA extension keyed by SHA-256 of `src`, arch, and `extra_cuda_cflags`."""
    from hibana.kernels.jit import load

    from hibana.hardware.gb10 import build_tag

    tag = build_tag()
    arch = os.environ["TORCH_CUDA_ARCH_LIST"]
    cflags = extra_cuda_cflags if extra_cuda_cflags is not None else ["-O3", "--use_fast_math"]
    h = hashlib.sha256(src.read_bytes())
    h.update(f"\0{arch}\0{' '.join(cflags)}".encode())
    revision = h.hexdigest()[:16]
    return load(
        name=f"{prefix}_{revision}_{tag}",
        sources=[str(src)],
        extra_cuda_cflags=cflags,
        verbose=False,
    )


def needed(target, cfg, tp_size: int = 1) -> list:
    """The extension loaders serving `target` under `cfg` calls at its first uses. A loader missing here still builds
    at its first use, as before; one listed that the target never calls only costs its build."""
    from hibana.kernels import (accept_match, fp8_gemv_cuda, gdn_verify, inkling, kv_copy, nemotron_moe, nf12,
                                nvfp4_moe, nvfp4_tc, shortlist_rescore, verify_attn_cuda, w3)
    if cfg.engine == "v1":
        from hibana.v1 import registry
        return list(registry.engine(target.name).kernels)
    spec = cfg.spec not in (None, "", "0")  # the server installs its resolved depth; None: a tool without speculation
    loaders = []
    if target.family == "inkling":
        loaders.append(inkling._module)
        if cfg.inkling_trunk == "nf12":
            loaders.append(nf12._module)
    if target.family == "nemochonk":
        from hibana.kernels import dsa_indexer, gdp, mxfp4_moe, mxfp8, sparse_mqa, wide_residual
        loaders += [gdp._module, gdp._conv_module, mxfp4_moe._module, mxfp8._small_module,
                    sparse_mqa._module, dsa_indexer._module, wide_residual._module]
        if cfg.nemochonk_trunk == "nf12":
            loaders.append(nf12._module)
    if target.name == "nemotron":
        loaders.append(nemotron_moe._module)
        if not cfg.w3_decode or (spec and cfg.proposer == "mtp"):  # the FP8 trunk's decode rows, or the MTP layer's
            loaders.append(fp8_gemv_cuda._module)
    # the NVFP4 experts' decode and verify (`MoeLayer.small_rows`); Qwen4 has no published 3-bit experts to serve instead
    w3_experts = cfg.w3_decode and cfg.flashnext_experts == "w3" and target.name != "qwen4"
    if target.family == "flashnext" and tp_size == 1 and not w3_experts:
        loaders.append(nvfp4_moe._module)
    if target.family == "flashnext":
        from hibana.model.flashnext import ple
        if cfg.flashnext_trunk == "nvfp4":  # its large matrices' decode and verify rows; the others are FP8
            loaders.append(nvfp4_tc._module)
        if cfg.flashnext_trunk in ("fp8", "nvfp4"):  # the FP8 trunk's decode and verify rows (`small_rows`), the MTP head's decode rows
            loaders += [inkling._module, fp8_gemv_cuda._module]
        if not ple.resident_on(cfg.ple_resident, tp_size):  # a table in device memory never reads the host maps
            loaders.append(ple._native)
    if spec:
        loaders.append(accept_match._module)
    if cfg.w3_decode or (spec and cfg.proposer == "mtp" and cfg.draft_head != "fp8"):  # 3-bit decode, or an MTP 2/3-bit draft head
        loaders.append(w3._module)
    if spec and cfg.proposer == "mtp" and cfg.draft_head != "fp8":
        loaders.append(shortlist_rescore._module)
    if target.family == "qwen38" and cfg.ssm_state == "fp32" and spec:
        loaders.append(gdn_verify.module)
    if target.family == "qwen38" and cfg.kv_format == "nvfp4" and cfg.verify_attention == "auto":
        loaders.append(verify_attn_cuda.module)
    if cfg.ssd:
        loaders.append(kv_copy.module)
    return loaders


def _build(loader, arch: str) -> None:
    # a failed build is left to the first use, which builds again and raises the compiler's error as before
    subprocess.run([sys.executable, "-c", "import importlib, sys; getattr(importlib.import_module(sys.argv[1]), sys.argv[2])()",
                    loader.__module__, loader.__qualname__], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, start_new_session=True, check=False, env=_child_env(arch))


def _child_env(arch: str) -> dict:
    """The server's environment with its own CUDA arch: the child's loader reads the arch from there."""
    env = dict(os.environ)
    env.pop("TORCH_CUDA_ARCH_LIST", None)
    env["HIBANA_CUDA_ARCH"] = arch
    return env


def start(target, cfg, tp_size: int = 1) -> None:
    """Compile what `needed` lists, each in a child process, while the caller loads the weights."""
    loaders = needed(target, cfg, tp_size)
    if not loaders:
        return
    arch = cfg.cuda_arch
    if not arch:
        import torch
        from hibana.hardware.gb10 import cuda_arch
        arch = cuda_arch(torch.cuda.current_device())
    if not arch.startswith("12."):  # SM120's block-scaled MMA, never called off it (`nvfp4_moe.supports`, Nemotron's small_rows)
        from hibana.kernels import nemotron_moe, nvfp4_moe
        loaders = [x for x in loaders if x not in (nemotron_moe._module, nvfp4_moe._module)]
    for loader in loaders:
        thread = threading.Thread(target=_build, args=(loader, arch), name=f"build {loader.__module__}", daemon=True)
        thread.start()
        _builds.append(thread)


def wait(log=None) -> float:
    """Wait for the builds `start` began; returns the seconds waited (logged past half a second). The pool plan sizes
    the pools from MemAvailable, which compilers still running would lower: on a cold start Inkling's KV pool came out
    7% smaller and the 27B's 3% while nvcc ran."""
    started = time.perf_counter()
    running = [t.name.removeprefix("build ") for t in _builds if t.is_alive()]
    while _builds:
        _builds.pop().join()
    waited = time.perf_counter() - started
    if log is not None and waited > 0.5:
        log(f"  waited {waited:.1f}s for kernel builds: {', '.join(running)}")
    return waited
