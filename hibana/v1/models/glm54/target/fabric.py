"""GLM tensor and pipeline parallel transport for one GPU per Spark.

The NCCL process group and the separate CPU group meet on Ethernet. The pinned
Hibana kernels carry four-way reductions and adjacent BF16 transfers on the
two ConnectX ports without relying on IP configuration for those ports.
"""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist

_BACKEND = None
_CPU = None
_EDGES = {}
_RING = None
_RING_LIMIT = 0
_ORDERED = False
_PREFILL = None


def _set_rdma_mode(mode: str) -> None:
    """Select once after initialization, identically on all four ranks."""
    global _RING, _RING_LIMIT, _ORDERED
    if mode not in {"baseline", "fast", "ordered"}:
        raise ValueError("Expected GLM54_RDMA=baseline, fast or ordered")
    _RING, _RING_LIMIT, _ORDERED = None, 0, False
    if mode != "baseline" and _BACKEND == "rdma":
        from hibana import distributed as tp

        if not tp._GROUP4_ALL:
            raise ValueError("GLM54_RDMA optimizations require the four-node ring")
        _RING, _RING_LIMIT, _ORDERED = tp._GROUP4, tp._GROUP4_MAX, mode == "ordered"


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", 1))


def _connect_edges() -> None:
    from hibana.kernels import rdma_oneshot as rdma

    r, n = rank(), world_size()
    ports = rdma._physical_ports()
    links = rdma._probe_topology(r, n, ports, rdma.roce_v1_gid)
    ring = rdma._find_ring4(links)
    if ring is None:
        raise RuntimeError("No four-Spark RoCE v1 ring for pipeline transfers")
    _, port_to = ring
    infos = [None] * n
    for (local, peer), port in port_to.items():
        if local == r:
            devices = ports[port][1]
            gids = [rdma.roce_v1_gid(d) for d in devices]
            _EDGES[peer] = rdma._module().OneShot(devices, gids, 1 << 20)
    dist.all_gather_object(infos, {peer: edge.info() for peer, edge in _EDGES.items()})
    for peer, edge in _EDGES.items():
        edge.connect(infos[peer][r])
    print(f"PP rank {r} direct peers {sorted(_EDGES)}", flush=True)
    dist.barrier()


def configure_ring(env, *, pipeline: bool = False) -> None:
    """Size the TP4 staging slots before the shared process group allocates them."""
    from hibana import distributed as tp

    tp.GROUP4_MAX_BYTES = (512 << 10) if pipeline else (int(env.get("GLM54_RDMA_MAX_MB", "8")) << 20)


def init(transport: str | None = None, *, pipeline: bool = True) -> int:
    """Join the torch process group, enabling the RoCE fast path by default."""
    global _BACKEND, _CPU
    if _BACKEND is not None:
        return rank()
    r, n = rank(), world_size()
    if n == 1:
        return 0
    mode = transport or os.environ.get("GLM54_FABRIC", "rdma")
    if mode not in {"rdma", "nccl", "gloo"}:
        raise ValueError("Expected GLM54_FABRIC=rdma, nccl or gloo")
    if mode == "gloo":
        from hibana import distributed as tp

        if not dist.is_initialized():
            dist.init_process_group("gloo", timeout=timedelta(minutes=10))
        tp.set_tp_info(r, n)
        _CPU = dist.group.WORLD
    else:
        if mode == "rdma" and n != 4:
            raise ValueError("The GLM RoCE ring requires four ranks")
        from hibana import distributed as tp

        if not dist.is_initialized():
            configure_ring(os.environ, pipeline=pipeline)
            tp.init_distributed(r, n, f"{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}", allreduce=mode)
        elif mode == "rdma" and not tp._GROUP4_ALL:
            # Distributed process group was already initialized with NCCL (e.g. HIBANA_TP_ALLREDUCE=nccl).
            mode = "nccl"
        if "GLOO_SOCKET_IFNAME" not in os.environ and os.environ.get("NCCL_SOCKET_IFNAME"):
            os.environ["GLOO_SOCKET_IFNAME"] = os.environ["NCCL_SOCKET_IFNAME"]
        _CPU = dist.new_group(backend="gloo", timeout=timedelta(minutes=10))
        if mode == "rdma" and pipeline:
            _connect_edges()
    _BACKEND = mode
    _set_rdma_mode(os.environ.get("GLM54_RDMA", "baseline"))
    return r


def init_prefill(when: str | None = None) -> None:
    """Connect the opt-in TP4 channel on all ranks before or after loading the model.

    An explicit call with no phase always initializes immediately. The runner
    precompiles even for a late connection, keeping nvcc out of peak residency.
    """
    global _PREFILL
    mode = os.environ.get("GLM54_PREFILL_FABRIC", "off")
    if mode == "off" or _PREFILL is not None:
        return
    from hibana.v1.models.glm54.target.kernels import prefill_ring

    phase = os.environ.get("GLM54_PREFILL_FABRIC_INIT", "before")
    tile = int(os.environ.get("GLM54_PREFILL_FABRIC_KIB", "512"))
    if mode not in ("sum", "share", "both") or phase not in ("before", "after"):
        raise ValueError("Expected prefill fabric off, sum, share or both, initialized before or after")
    if tile not in prefill_ring.TILES_KIB:
        raise ValueError(f"Expected GLM54_PREFILL_FABRIC_KIB in {prefill_ring.TILES_KIB}")
    if _BACKEND != "rdma" or world_size() != 4 or _EDGES:
        raise ValueError("Prefill fabric requires TP4 over RDMA")
    if when is not None and when != phase:
        if when == "before":
            prefill_ring.module()
        return
    _PREFILL = prefill_ring.Channel(rank(), _CPU, mode, tile)


def close_prefill() -> None:
    """Collective teardown. All captures using the channel must have finished."""
    global _PREFILL
    if _PREFILL is None:
        return
    torch.cuda.synchronize()
    barrier()
    _PREFILL.native.drain()
    barrier()
    _PREFILL.native.close()
    _PREFILL = None


def sum_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """Consume a local FP32 output projection and round only after the TP4 sum."""
    if _PREFILL is not None and _PREFILL.use_sum(x):
        return _PREFILL.transfer(x, 0, sum_to_bf16=True)
    if _RING is not None and hasattr(_RING, "all_reduce_fp32_to_bf16") and x.is_cuda and x.dtype == torch.float32 and x.numel():
        out = torch.empty_like(x, dtype=torch.bfloat16)
        return all_reduce_fp32_to_bf16(out, x)
    return all_reduce(x).to(torch.bfloat16)


def neighbor_dir(peer_rank: int) -> int:
    """Return 0 (left) or 1 (right) if peer_rank is a 1-hop ring neighbor, else -1."""
    if _RING is not None and hasattr(_RING, "neighbor_dir"):
        return int(_RING.neighbor_dir(peer_rank))
    return -1


def send_recv_1hop(out: torch.Tensor, x: torch.Tensor, send_dir: int, recv_dir: int) -> torch.Tensor:
    """Direct 1-hop neighbor exchange on the 4-rank ring (zero extra QPs, 4x less traffic)."""
    if _RING is None or not hasattr(_RING, "send_recv_1hop"):
        raise RuntimeError("send_recv_1hop requires optimized Group4 ring")
    x_c, o_c = x.contiguous(), out.contiguous()
    if x_c.nbytes <= _RING_LIMIT:
        _RING.send_recv_1hop(o_c, x_c, send_dir, recv_dir)
    else:
        step = _RING_LIMIT // x_c.element_size()
        xf, of = x_c.view(-1), o_c.view(-1)
        for start in range(0, xf.numel(), step):
            _RING.send_recv_1hop(of[start : start + step], xf[start : start + step], send_dir, recv_dir)
    if o_c is not out:
        out.copy_(o_c)
    return out


def all_reduce_fp32_to_bf16(
    out: torch.Tensor, x: torch.Tensor, residual: torch.Tensor | None = None
) -> torch.Tensor:
    """Fused FP32 all-reduce -> BF16 cast (+ optional BF16 residual add)."""
    if (
        _RING is not None
        and hasattr(_RING, "all_reduce_fp32_to_bf16")
        and x.is_cuda
        and x.dtype == torch.float32
        and out.dtype == torch.bfloat16
        and x.numel()
    ):
        y, o = x.contiguous(), out.contiguous()
        r = residual.contiguous() if residual is not None else None
        if y.nbytes <= _RING_LIMIT:
            _RING.all_reduce_fp32_to_bf16(o, y, r)
        else:
            step = _RING_LIMIT // 4
            yf, of = y.view(-1), o.view(-1)
            rf = r.view(-1) if r is not None else None
            for start in range(0, yf.numel(), step):
                _RING.all_reduce_fp32_to_bf16(
                    of[start : start + step],
                    yf[start : start + step],
                    rf[start : start + step] if rf is not None else None,
                )
        if o is not out:
            out.copy_(o)
        return out
    reduced = all_reduce(x).to(out.dtype)
    if residual is not None:
        reduced = residual + reduced
    out.copy_(reduced)
    return out


def control_group():
    """CPU process group for coordinating the four ranks during weight loading."""
    return _CPU


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier(group=_CPU)


def _direct(x: torch.Tensor, peer: int) -> bool:
    if peer not in _EDGES or not x.is_cuda:
        return False
    if x.dtype == torch.bfloat16:
        return x.numel() % 16 == 0
    return x.dtype == torch.int32 and x.numel() % 4 == 0


def _transfer(x: torch.Tensor, peer: int, receive: bool) -> None:
    # Sum the sender's hidden states with negative zero on the receiving end.
    # The sender keeps its original tensor. The exchanged chunks have 32-byte sizes.
    edge = _EDGES[peer]
    count = edge.max_bytes() // 2
    # Preserve integer bits exactly. Each byte is representable in BF16.
    integers = x.dtype == torch.int32
    flat = x.view(-1).view(torch.uint8) if integers else x.view(-1)
    for start in range(0, flat.numel(), count):
        part = flat[start : start + count]
        if integers:
            buf = torch.zeros_like(part, dtype=torch.bfloat16) if receive else part.to(torch.bfloat16)
            edge.all_reduce(buf)
            if receive:
                part.copy_(buf)
        elif receive:
            if part.data_ptr() % 16:
                buf = torch.full_like(part, -0.0)
                edge.all_reduce(buf)
                part.copy_(buf)
            else:
                edge.all_reduce(part.fill_(-0.0))
        else:
            edge.all_reduce(part.clone())


def send(x: torch.Tensor, dst: int) -> None:
    """Send to a rank matched by recv, ordered on the current stream for CUDA."""
    x = x.contiguous()
    if _direct(x, dst):
        _transfer(x, dst, False)
    elif x.is_cuda and _BACKEND == "gloo":
        dist.send(x.cpu(), dst=dst)
    else:
        dist.send(x, dst=dst, group=None if x.is_cuda else _CPU)


def recv(x: torch.Tensor, src: int) -> torch.Tensor:
    """Receive into x from the specified rank, with the shape known at both ends."""
    y = x.contiguous()
    if _direct(y, src):
        _transfer(y, src, True)
    elif x.is_cuda and _BACKEND == "gloo":
        cpu = torch.empty_like(y, device="cpu")
        dist.recv(cpu, src=src)
        y.copy_(cpu)
    else:
        dist.recv(y, src=src, group=None if x.is_cuda else _CPU)
    if y is not x:
        x.copy_(y)
    return x


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Sum x in place across the ranks."""
    if _RING is not None and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and x.numel():
        y = x.contiguous()
        if _ORDERED and y.dtype == torch.bfloat16 and y.nbytes >= 512 << 10:
            # Hibana chooses a BF16 reduce-scatter for aligned multiples of 256
            # bytes >= 512 KiB. A 128-byte tail keeps both chunks on the
            # rank-ordered FP32 path, with one BF16 rounding at the end.
            flat = y.view(-1)
            step = _RING_LIMIT // 2
            for start in range(0, flat.numel(), step):
                part = flat[start : start + step]
                if part.nbytes >= 512 << 10 and part.nbytes % 256 == 0:
                    _RING.all_reduce(part[:-64])
                    part = part[-64:]
                _RING.all_reduce(part)
        elif y.nbytes <= _RING_LIMIT:
            _RING.all_reduce(y)
        else:
            for part in y.view(-1).split(_RING_LIMIT // y.element_size()):
                _RING.all_reduce(part)
        if y is not x:
            x.copy_(y)
        return x
    if world_size() == 1:
        return x
    if x.is_cuda and _BACKEND != "gloo":
        from hibana import distributed as tp

        return tp.all_reduce(x)
    y = x.cpu().contiguous()
    dist.all_reduce(y, group=_CPU)
    if x is not y:
        x.copy_(y)
    return x


def all_gather(x: torch.Tensor) -> torch.Tensor:
    """Concatenate rank-local shards on the last dimension."""
    if _RING is not None and x.is_cuda and 0 < x.nbytes <= _RING_LIMIT:
        y = x.contiguous()
        out = y.new_empty((*y.shape[:-1], 4 * y.shape[-1]))
        _RING.all_gather(out, y, y.shape[-1] * y.element_size())
        return out
    if world_size() == 1:
        return x
    if x.is_cuda and _BACKEND != "gloo":
        from hibana import distributed as tp

        return tp.all_gather(x)
    y = x.cpu().contiguous()
    out = [torch.empty_like(y) for _ in range(world_size())]
    dist.all_gather(out, y, group=_CPU)
    return torch.cat(out, dim=-1).to(x.device)


def share(x: torch.Tensor, src: int) -> torch.Tensor:
    """Return a rank's contiguous payload on all four GPUs, preserving its bits."""
    if _PREFILL is not None and _PREFILL.use_share(x):
        return _PREFILL.transfer(x, src, sum_to_bf16=False)
    y = x.contiguous()
    if (
        _RING is not None
        and hasattr(_RING, "broadcast_ring")
        and os.environ.get("GLM54_RDMA_BCAST", "0") == "1"
        and y.is_cuda
        and y.numel()
    ):
        out = y if rank() == src else torch.empty_like(y)
        if out.nbytes <= _RING_LIMIT:
            _RING.broadcast_ring(out, src)
        else:
            step = _RING_LIMIT // out.element_size()
            flat = out.view(-1)
            for start in range(0, flat.numel(), step):
                _RING.broadcast_ring(flat[start : start + step], src)
        return out
    if _RING is not None and y.is_cuda and y.numel():
        if y.nbytes <= _RING_LIMIT:
            out = y.new_empty((4, *y.shape))
            _RING.all_gather(out, y)
            # Large index tables live across the recurrent block. Keeping
            # a slice would retain the other three ranks' dummy tables.
            if y.dtype in (torch.int16, torch.int32) and y.nbytes >= 1 << 20:
                return out[src].clone()
            return out[src]
        # Avoid two full-sized 4-rank temporaries when only one rank is needed.
        out = torch.empty_like(y)
        step = _RING_LIMIT // y.element_size()
        flat = y.view(-1)
        for start in range(0, y.numel(), step):
            part = flat[start : start + step]
            gathered = y.new_empty((4, part.numel()))
            _RING.all_gather(gathered, part)
            out.view(-1)[start : start + step].copy_(gathered[src])
            del gathered
        return out
    packed = y.reshape(-1).view(torch.uint8)
    return all_gather(packed).view(x.dtype).view(world_size(), *x.shape)[src]


def broadcast(x: torch.Tensor, src: int = 0) -> torch.Tensor:
    """Share a control tensor with all ranks, returning the same tensor."""
    if _RING is not None and x.is_cuda and x.numel():
        # Include messages over 64 KiB. NCCL falls back to the management LAN.
        return x.copy_(share(x, src))
    if world_size() == 1 or x.numel() == 0:
        return x
    if _BACKEND == "rdma" and x.is_cuda and x.nbytes <= 64 << 10:
        # Keep the sender on the same stream as the receives, even in CUDA graphs.
        data = all_gather(x.reshape(-1)).view(world_size(), -1)
        x.copy_(data[src].view_as(x))
    else:
        y = x.contiguous() if _BACKEND != "gloo" else x.cpu().contiguous()
        dist.broadcast(y, src=src, group=None if y.is_cuda else _CPU)
        if y is not x:
            x.copy_(y)
    return x


def close() -> None:
    """Tear down after the last operation. Call on all ranks after a normal run."""
    global _BACKEND, _CPU
    if not dist.is_initialized():
        return
    close_prefill()
    if _BACKEND != "gloo":
        from hibana import distributed as tp

        torch.cuda.synchronize()
        tp.expect_peer_exit()
    barrier()
    _EDGES.clear()
    _set_rdma_mode("baseline")
    if _BACKEND == "rdma":
        tp._GROUP4 = None
    if _CPU is not None and _CPU != dist.group.WORLD:
        dist.destroy_process_group(_CPU)
    _CPU = None
    dist.destroy_process_group()
    _BACKEND = None
