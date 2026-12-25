"""Optional 512-row, eight-segment BF16 prefill reductions on a GB10 ring."""

from __future__ import annotations

import hashlib
import os
import sys
from functools import lru_cache, partial
from pathlib import Path

import torch
import torch.distributed as dist

from hibana.v1.models.glm54.target import fabric

_SRC = Path(__file__).with_name("csrc") / "prefill_bf16.cu"
_HEADER = _SRC.with_suffix(".cuh")
STRIPES = (1, 2, 3, 4, 6, 8)
SHAPE = (512, 6144)


def setting():
    value = os.environ.get("GLM54_PREFILL_BF16", "0")
    if value not in {"0", "1", "2", "3", "4", "6", "8"}:
        raise ValueError("GLM54_PREFILL_BF16 must be 0, 1, 2, 3, 4, 6 or 8")
    return int(value)


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("GLM54 BF16 prefill ring requires GB10 (SM121)")
    rev = hashlib.sha256(_SRC.read_bytes() + _HEADER.read_bytes()).hexdigest()[:16]
    return load(
        name=f"glm54_prefill_bf16_{abi_tag()}_{rev}_sm121",
        sources=sources([_SRC], [_HEADER]),
        # Match Hibana's FP32 add followed by BF16 conversion at every hop.
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_121,code=sm_121"],
        extra_include_paths=[str(Path(sys.prefix) / "ibverbs/usr/include")],
        extra_ldflags=["-l:libibverbs.so.1"],
    )


def eligible(x):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape == SHAPE
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def orientation(rank, cycle):
    # _find_ring4 starts at 0 and uses its first active port as "right".
    # A reversed physical cycle changes which addition rounds at each hop.
    if tuple(cycle) not in ((0, 1, 2, 3), (0, 3, 2, 1)):
        raise RuntimeError("BF16 prefill requires a physical four-rank cycle")
    pos = cycle.index(rank)
    return pos, cycle[(pos - 1) % 4], cycle[(pos + 1) % 4]


class Channels:
    """Share the main channel's collective startup and teardown barriers."""

    def __init__(self, main, mlp, cycle):
        self.main, self.mlp, self.cycle = main, mlp, tuple(cycle)
        self.run = main.run

    def drain(self):
        self.main.drain()
        self.mlp.drain()

    def close(self):
        try:
            self.mlp.close()
        finally:
            self.main.close()

    def reduce(self, x, *, stripes):
        # Preserve Hibana's dispatch for every partial tile. Short tails
        # can use an FP32 sum with one rounding instead of a BF16 chain.
        if not eligible(x):
            return fabric.all_reduce(x)
        return self.reduce_mlp_tile(x, stripes)

    def reduce_mlp_tile(self, x, stripes):
        x.record_stream(torch.cuda.current_stream(x.device))
        self.mlp.run(x, stripes)
        return x


def reduction():
    """Select once per layer. Allow an initialized channel to idle between prompts."""
    stripes = setting()
    if not stripes or fabric._RING is None or fabric._ORDERED:
        return fabric.all_reduce
    channel = fabric._PREFILL
    if channel is None or not isinstance(channel.native, Channels):
        raise RuntimeError("Enable GLM54_PREFILL_BF16 and GLM54_PREFILL_FABRIC=both before loading")
    return partial(channel.native.reduce, stripes=stripes)


def calibration(rank, channel, stripes, control):
    """Require the active Hibana orientation and rounding before using model data."""
    patterns = [
        [4096.0, 1.0, -4096.0, 0.5],
        [1.0, -(2**20), 0.5, 2**20],
        [1.0, 2**-8, 2**-9, 0.0],
        [-0.0] * 4,
        [2**-126, -(2**-126), 2**-128, 0.0],
        [1.0, 2.0, 4.0, 8.0],
        [2**24, 0.25, 0.5, -(2**24)],
        [-2.0, 1.0, 0.125, 0.25],
    ]
    values = torch.tensor(patterns, dtype=torch.bfloat16, device="cuda")[:, rank]
    local = values.repeat(SHAPE[0], SHAPE[1] // len(values))
    original = fabric.all_reduce(local.clone())
    if not eligible(local):
        raise RuntimeError("Unexpected BF16 prefill calibration shape")
    result = channel.reduce(local, stripes=stripes)
    ok = torch.equal(result.view(torch.uint8), original.view(torch.uint8))
    matched = [None] * 4
    dist.all_gather_object(matched, ok, group=control)
    if not all(matched):
        raise RuntimeError(f"BF16 prefill failed Hibana calibration on cycle {channel.cycle}: {matched}")


@torch.inference_mode(False)
def connect(main, rank, control, ports, ring, gid):
    """Use the same discovered port pairs, with fresh queue pairs and bounded staging."""
    if fabric._RING is None or fabric._ORDERED or fabric._RING_LIMIT < 6 << 20:
        raise ValueError("GLM54_PREFILL_BF16 needs TP4 with GLM54_RDMA=fast")
    cycle, port_to = ring
    pos, left, right = orientation(rank, cycle)
    devices = [d for peer in (left, right) for d in ports[port_to[rank, peer]][1]]
    gids = [gid(d) for d in devices]
    if len(set(devices)) != 4 or any(g is None for g in gids):
        raise RuntimeError("Expected four active RoCE halves for BF16 prefill")
    stripes = setting()
    channel = module().Ring(pos)
    try:
        info = channel.open(devices, gids)
        peers = [None] * 4
        dist.all_gather_object(peers, (tuple(cycle), stripes, info), group=control)
        if any((c, s) != (tuple(cycle), stripes) for c, s, _ in peers):
            raise RuntimeError("Workers disagree on the physical BF16 ring or stripe count")
        channel.connect(peers[left][2], peers[right][2])
        torch.cuda.synchronize()
        dist.barrier(group=control)
        both = Channels(main, channel, cycle)
        calibration(rank, both, stripes, control)
        print(
            f"rank={rank} BF16 prefill cycle={cycle} stripes={stripes} pinned={module().pinned_bytes}",
            flush=True,
        )
        return both
    except BaseException:
        channel.close()
        raise
