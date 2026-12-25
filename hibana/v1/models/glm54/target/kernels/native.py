"""Give Ninja stable input paths and ABI/architecture tags across launches of GLM-5.4 CUDA code."""

import hashlib
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory


def abi_tag() -> str:
    """Short Python/PyTorch/CUDA ABI tag so extension binaries never collide across upgrades."""
    import torch

    pt = re.sub(r"[^0-9a-zA-Z]+", "", torch.__version__.split("+")[0])
    cu = re.sub(r"[^0-9a-zA-Z]+", "", str(torch.version.cuda or "cpu"))
    return f"py{sys.version_info.major}{sys.version_info.minor}_pt{pt}_cu{cu}"


def sm120_arch(device=None) -> int:
    """Return 120 or 121 for Blackwell SM120/SM121 GPUs, honoring TORCH_CUDA_ARCH_LIST and EngineConfig.cuda_arch."""
    import torch
    from hibana.hardware.gb10 import build_arch

    override = os.environ.get("TORCH_CUDA_ARCH_LIST") or build_arch()
    if override:
        m = re.search(r"(12)\.(0|1)", override)
        if m:
            return int(m.group(1)) * 10 + int(m.group(2))
    major, minor = torch.cuda.get_device_capability(device)
    arch = 10 * major + minor
    if arch not in (120, 121):
        raise RuntimeError(f"GLM-5.4 SM120/SM121 kernel requires compute capability 12.0 or 12.1 (got {major}.{minor})")
    return arch


def sources(units: Sequence[Path], headers: Sequence[Path] = ()) -> list[str]:
    """Stage only the requested translation units and local includes in the Torch cache.

    A new checkout path would otherwise change the compile command for
    every extension. Keep Torch and Ninja responsible for the build flags,
    toolchain, external dependencies and binary cache.
    """
    from torch.utils.cpp_extension import get_default_build_root

    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()).resolve()
    parent = root / "glm54-sources"
    payloads = {f.name: f.read_bytes() for f in (*units, *headers)}
    if not units or len(payloads) != len(units) + len(headers):
        raise ValueError("Expected distinct CUDA file names and at least one translation unit")
    digest = hashlib.sha256()
    for name, data in sorted(payloads.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    target = parent / digest.hexdigest()
    if not target.exists():
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent) as temp:
            for name, data in payloads.items():
                (Path(temp) / name).write_bytes(data)
            try:
                Path(temp).rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if target.is_symlink() or {f.name for f in target.iterdir()} != set(payloads):
        raise RuntimeError(f"Unexpected CUDA source directory {target}")
    for name, data in payloads.items():
        file = target / name
        if file.is_symlink() or not file.is_file() or file.read_bytes() != data:
            raise RuntimeError(f"CUDA cache does not match {file}")
    return [str(target / unit.name) for unit in units]
