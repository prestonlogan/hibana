"""Hardware constraints for the discrete RTX PRO 6000 Blackwell."""

GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell"
GPU_NAMES = (
    GPU_NAME,
    f"{GPU_NAME} Workstation Edition",
    f"{GPU_NAME} Max-Q Workstation Edition",
    f"{GPU_NAME} Server Edition",
)
COMPUTE_CAPABILITY = (12, 0)
MIN_DRIVER_MAJOR = 580
MIN_DEVICE_MEMORY_BYTES = 90 * 2**30  # a nominal 96 GB board reports less usable VRAM
UNIFIED_PHYSICAL_MEMORY = False
