"""Native value pass for the paired TP4 sparse prefill kernel on GB10."""

import hashlib
from functools import lru_cache
from pathlib import Path

import torch

_SOURCE = Path(__file__).with_name("csrc") / "pair_values.cu"


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("Shared sparse values require GB10")
    rev = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    return load(
        name=f"glm54_pair_values_{abi_tag()}_{rev}_sm121",
        sources=sources([_SOURCE]),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_121,code=sm_121"],
    )
