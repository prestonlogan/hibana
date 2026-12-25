"""Independent, bounded prefill channel on the physical TP4 ring."""

from __future__ import annotations

import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

_SRC = Path(__file__).with_name("csrc") / "prefill_ring.cu"
_HEADER = _SRC.with_suffix(".cuh")
TILES_KIB = (128, 256, 512, 1024)


@lru_cache(maxsize=1)
def module():
    from torch.utils.cpp_extension import load

    from hibana.v1.models.glm54.target.kernels import prefill_bf16
    from hibana.v1.models.glm54.target.kernels.native import abi_tag, sources

    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("GLM54 prefill ring requires GB10 (SM121)")
    # Also prebuild the optional channel before late model-resident setup.
    if prefill_bf16.setting():
        prefill_bf16.module()
    rev = hashlib.sha256(_SRC.read_bytes() + _HEADER.read_bytes()).hexdigest()[:16]
    # GB10 only. Do not enable fast math or flush FP32 subnormals.
    return load(
        name=f"glm54_prefill_ring_{abi_tag()}_{rev}_sm121",
        sources=sources([_SRC], [_HEADER]),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_121,code=sm_121"],
        extra_include_paths=[str(Path(sys.prefix) / "ibverbs/usr/include")],
        extra_ldflags=["-l:libibverbs.so.1"],
    )


def neighbors(rank, cycle, port_to):
    """The forward FP32 dependency requires physical edges 0->1->2->3."""
    if len(cycle) != 4 or any((r, (r + 1) % 4) not in port_to for r in range(4)):
        raise RuntimeError("Prefill requires rank order 0-1-2-3 around the physical ring")
    return (rank + 3) % 4, (rank + 1) % 4


@torch.inference_mode(False)
def connect(rank, control):
    from hibana.kernels import rdma_oneshot as rdma

    from hibana.v1.models.glm54.target.kernels import prefill_bf16

    stripes = prefill_bf16.setting()
    native = module()
    # Reuse Hibana's RoCE v1 beacon discovery. No IP or fabric changes.
    ports = rdma._physical_ports()
    links = rdma._probe_topology(rank, 4, ports, rdma.roce_v1_gid)
    ring = rdma._find_ring4(links)
    if ring is None:
        raise RuntimeError("No direct-cabled RoCE v1 ring for prefill")
    previous, following = neighbors(rank, *ring)
    port_to = ring[1]
    devices = [d for peer in (previous, following) for d in ports[port_to[rank, peer]][1]]
    gids = [rdma.roce_v1_gid(d) for d in devices]
    if len(set(devices)) != 4 or any(g is None for g in gids):
        raise RuntimeError("Prefill requires four independent active RoCE v1 devices")
    channel = native.Ring(rank)
    try:
        info = channel.open(devices, gids)
        all_info = [None] * 4
        dist.all_gather_object(all_info, (stripes, info), group=control)
        if any(n != stripes for n, _ in all_info):
            raise RuntimeError("Workers disagree on GLM54_PREFILL_BF16")
        channel.connect(all_info[previous][1], all_info[following][1])
        torch.cuda.synchronize()
        dist.barrier(group=control)
        if stripes:
            return prefill_bf16.connect(channel, rank, control, ports, ring, rdma.roce_v1_gid)
        return channel
    except BaseException:
        channel.close()
        raise


class Channel:
    def __init__(self, rank, control, mode, tile_kib):
        self.sums = mode in ("sum", "both")
        self.shares = mode in ("share", "both")
        self.tile_kib = tile_kib
        self.native = connect(rank, control)
        print(
            f"rank={rank} prefill fabric={mode} tile_kib={tile_kib} pinned={module().pinned_bytes}",
            flush=True,
        )

    def use_sum(self, x):
        return (
            self.sums
            and x.is_cuda
            and x.dtype == torch.float32
            and x.ndim == 2
            and x.shape[1] == 6144
            and 128 <= x.shape[0] <= 16384
        )

    def use_share(self, x):
        if not self.shares or not x.is_cuda or x.ndim != 2 or not 128 <= x.shape[0] <= 16384:
            return False
        # Embeddings, latent QKV and DSA indices. Weight loading and tiny
        # controls deliberately keep their established paths.
        return (x.dtype == torch.bfloat16 and x.shape[1] in (2624, 6144)) or (
            x.dtype in (torch.int16, torch.int32) and x.shape[1] == 2048
        )

    def transfer(self, x, src, *, sum_to_bf16):
        # The caller orders producers and consumers with stream events.
        # Keep inputs allocated on a compute stream alive through our last
        # async access even if their Python references are released early.
        x.record_stream(torch.cuda.current_stream(x.device))
        local = x.contiguous()
        if local.data_ptr() % 16:
            local = local.clone()
        out = torch.empty_like(local, dtype=torch.bfloat16 if sum_to_bf16 else local.dtype)
        self.native.run(out, local, src, sum_to_bf16, self.tile_kib << 10)
        return out
