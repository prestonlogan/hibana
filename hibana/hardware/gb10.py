"""The hardware targets: one GB10 (DGX Spark) or one Jetson AGX Thor. Allocation strategies must share this host budget.

Both put one Blackwell GPU on about 128 GB of unified LPDDR5X at about the same bandwidth, so the host budget below is
theirs alike. Their tensor cores differ: GB10 (SM 12.1) runs the SM120 kernels, Thor (SM 11.0, 20 SMs against GB10's
48) the SM100 family's, so a kernel built or tuned for one is chosen by `sm120`, never assumed.
"""
import os
import re
from functools import lru_cache

# (name, compute capability) -> the architecture the JIT-built CUDA kernels target (HIBANA_CUDA_ARCH's default)
GPUS = {("NVIDIA GB10", (12, 1)): "12.1a", ("NVIDIA Thor", (11, 0)): "11.0a"}
CAPABILITIES = frozenset(cap for _, cap in GPUS)
MIN_DRIVER_MAJOR = 580
MIN_TOTAL_MEMORY_KIB = 110_000_000
HOST_FLOOR_KIB = 6 * 1024 * 1024  # 6 GiB MemAvailable the pools leave for the OS and other programs (HIBANA_HOST_FLOOR_GIB);
# admission holds and the memory guard act at half of it
UNIFIED_PHYSICAL_MEMORY = True


def supported() -> str:
    return " or ".join(f"{name} (SM {major}.{minor})" for (name, (major, minor)) in GPUS)


@lru_cache(maxsize=None)
def cuda_arch(device_index: int = 0) -> str:
    """The architecture this GPU's JIT-built kernels target: its entry in GPUS, else `<major>.<minor>a`."""
    import torch
    cap = torch.cuda.get_device_capability(device_index)
    return GPUS.get((torch.cuda.get_device_name(device_index), cap), f"{cap[0]}.{cap[1]}a")


@lru_cache(maxsize=None)
def sm120(device_index: int | None = 0) -> bool:
    """True on GB10's SM120 family, whose kernels (FlashInfer's sm120 CUTLASS and b12x CuTe modules) do not run on Thor."""
    import torch
    return torch.cuda.get_device_capability(device_index)[0] == 12


def build_arch() -> str:
    """The architecture the CUDA extensions build for: HIBANA_CUDA_ARCH, else the current GPU's (`cuda_arch`)."""
    import torch
    from hibana.engine.config import current
    return current().cuda_arch or cuda_arch(torch.cuda.current_device())


def build_tag() -> str:
    """Sets TORCH_CUDA_ARCH_LIST (unless set) to `build_arch()` and names the architecture it holds, for the extension's
    name: torch's build directory is keyed by that name, so builds for GB10 and Thor never stand in for each other."""
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not arch:
        arch = build_arch()
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return "sm" + re.sub(r"[^0-9a-z]+", "", arch.lower())
