"""NemoChonk's own CUDA kernels. Each module builds its source under csrc on first use (`hibana.kernels.builds`)."""

from __future__ import annotations

from pathlib import Path


def load(source: str, *cflags: str):
    """The extension built from csrc/<source>.cu."""
    from hibana.kernels.builds import load_cuda_extension
    return load_cuda_extension(f"hibana_nemochonk_{source}", Path(__file__).with_name("csrc") / f"{source}.cu",
                               extra_cuda_cflags=["-O3", *cflags])
