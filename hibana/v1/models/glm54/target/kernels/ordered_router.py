"""FP32 score projection with the measured GB10 eight-row accumulation order."""

import hashlib
from functools import lru_cache
from pathlib import Path

import torch

_SOURCE = Path(__file__).with_name("csrc") / "router.cu"


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("Ordered routing is specialized for GB10")
    rev = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    return load(
        name=f"glm54_router_{abi_tag()}_{rev}_sm121a",
        sources=sources([_SOURCE]),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_121a,code=sm_121a"],
    )


def pack(weight):
    if weight.dtype != torch.bfloat16 or weight.shape != (256, 6144):
        raise ValueError("Expected the original 256 x 6144 BF16 gate")
    return weight.view(256, 24, 16, 16).transpose(1, 2).contiguous()


def unpack(packed):
    """Recover the exact FP32 cuBLAS matrix, in one strided cast."""
    if packed.dtype != torch.bfloat16 or packed.shape != (256, 16, 24, 16) or not packed.is_contiguous():
        raise ValueError("Expected the packed 256 x 16 x 24 x 16 BF16 gate")
    weight = packed.transpose(1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    return weight.view(256, 6144)


def packed_only(router, storage):
    if storage not in ("packed", "full"):
        raise ValueError("GLM54_ROUTER_STORAGE must be full or packed")
    if storage == "packed" and router != "ordered":
        raise ValueError("Packed-only storage requires GLM54_ROUTER=ordered")
    return storage == "packed"
