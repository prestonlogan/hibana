"""Exact top-k page selection for the DSA indexer's prompt path (csrc/dsa_topk.cu)."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "csrc" / "dsa_topk.cu"


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_dsa_topk_{rev}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)
