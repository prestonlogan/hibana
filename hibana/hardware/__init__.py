"""Hardware profiles and validation shared by the launcher and engine."""

from dataclasses import dataclass

from hibana.hardware import gb10, rtx_pro_6000


@dataclass(frozen=True)
class HardwareProfile:
    names: tuple[str, ...]
    capability: tuple[int, int]
    unified_memory: bool
    min_driver_major: int
    min_host_memory_kib: int = 0
    min_device_memory_bytes: int = 0

    def check_host(self, machine: str, mem_total_kib: int) -> None:
        if self.unified_memory and machine != "aarch64":
            raise RuntimeError("host architecture must be aarch64 (a DGX Spark)")
        if machine not in ("aarch64", "x86_64"):
            raise RuntimeError(f"unsupported host architecture {machine}; expected aarch64 or x86_64")
        if mem_total_kib < self.min_host_memory_kib:
            raise RuntimeError("at least 120 GB host memory is required")

    def check_device_memory(self, total_bytes: int) -> None:
        if total_bytes < self.min_device_memory_bytes:
            raise RuntimeError(f"GPU needs at least {self.min_device_memory_bytes / 2**30:.0f} GiB of device memory; "
                               f"found {total_bytes / 2**30:.1f} GiB")


GB10 = HardwareProfile((gb10.GPU_NAME,), gb10.COMPUTE_CAPABILITY, gb10.UNIFIED_PHYSICAL_MEMORY, gb10.MIN_DRIVER_MAJOR,
                       min_host_memory_kib=gb10.MIN_TOTAL_MEMORY_KIB)
RTX_PRO_6000 = HardwareProfile(rtx_pro_6000.GPU_NAMES, rtx_pro_6000.COMPUTE_CAPABILITY,
                              rtx_pro_6000.UNIFIED_PHYSICAL_MEMORY, rtx_pro_6000.MIN_DRIVER_MAJOR,
                              min_device_memory_bytes=rtx_pro_6000.MIN_DEVICE_MEMORY_BYTES)


def select_profile(name: str, capability: tuple[int, int]) -> HardwareProfile:
    for profile in (GB10, RTX_PRO_6000):
        if name in profile.names and capability == profile.capability:
            return profile
    raise RuntimeError(f"unsupported GPU {name} SM {capability[0]}.{capability[1]}; "
                       "expected NVIDIA GB10 SM 12.1 or NVIDIA RTX PRO 6000 Blackwell SM 12.0")


def device_profile(device) -> HardwareProfile:
    """Identify a CUDA device. CPU-only tools retain the original host budget."""
    if device is None:
        return GB10
    import torch
    device = torch.device(device)
    if device.type != "cuda":
        return GB10
    properties = torch.cuda.get_device_properties(device)
    profile = select_profile(properties.name, (properties.major, properties.minor))
    profile.check_device_memory(properties.total_memory)
    return profile
