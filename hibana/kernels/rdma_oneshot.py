"""Multi-rank one-shot and 4-rank ring all-reduce / all-gather over RDMA (csrc/rdma_oneshot.cu), compiled on first use.

DGX Spark has no GPUDirect RDMA, so NCCL stages each step through host buffers and a proxy thread. This exchanges
partials through cudaHostAlloc buffers registered with the ConnectX-7 RDMA devices:
- TP=2 (`OneShot`): one exchange across both PCIe halves (~19 us at 160 KiB, bitwise NCCL).
- TP=4 (`Group4`): auto-discovers via UD beacons whether the four Sparks share a switched fabric (1-hop all-to-all mesh)
  or a direct-cabled 2-port ring (2-hop cut-through bidirectional ring across all 4 RDMA halves per Spark, 1.5x M wire
  traffic per port, canonical rank-order reduction/gather for bitwise agreement across all 4 ranks).
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch.distributed as dist

from hibana.kernels.jit import load

from hibana.engine.config import current

_SRC = Path(__file__).resolve().parent / "csrc" / "rdma_oneshot.cu"
_SYSFS = Path("/sys/class/infiniband")
IPV4_GID = "0000:0000:0000:0000:0000:ffff:"


@lru_cache(maxsize=1)
def _module():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_rdma_oneshot_{revision}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"],
                extra_include_paths=[str(Path(sys.prefix) / "ibverbs/usr/include")],
                extra_ldflags=["-l:libibverbs.so.1"], verbose=False)


def _port_active(device: str) -> bool:
    try:
        return (_SYSFS / device / "ports/1/state").read_text().strip().startswith("4:")
    except OSError:
        return False


def roce_v2_ipv4_gid(device: str) -> int | None:
    """The index of `device`'s RoCE v2 GID that holds an IPv4 address, or None (an unconnected port)."""
    port = _SYSFS / device / "ports/1"
    for entry in sorted((port / "gid_attrs/types").iterdir(), key=lambda p: int(p.name)):
        try:
            kind = entry.read_text().strip()
        except OSError:  # empty table entries do not read
            continue
        if kind == "RoCE v2" and (port / "gids" / entry.name).read_text().startswith(IPV4_GID):
            return int(entry.name)
    return None


def roce_v1_gid(device: str) -> int | None:
    """The index of `device`'s RoCE v1 (L2 EUI-64) GID for direct-cabled links without IPv4."""
    port = _SYSFS / device / "ports/1"
    for entry in sorted((port / "gid_attrs/types").iterdir(), key=lambda p: int(p.name)):
        try:
            kind = entry.read_text().strip()
        except OSError:
            continue
        if "RoCE v1" in kind and not (port / "gids" / entry.name).read_text().strip().startswith("0000:0000:0000:0000:0000:0000:0000:0000"):
            return int(entry.name)
    return None


def _physical_ports() -> list[tuple[str, list[str]]]:
    """Active ConnectX-7 physical ports grouped as [(port_tag, [half0, half1]), ...], half0 = p1s0, half1 = P2p1s0."""
    groups: dict[str, list[str]] = {}
    for d in sorted(_SYSFS.iterdir()):
        if not _port_active(d.name):
            continue
        m = re.search(r"(f\d+)$", d.name)
        tag = m.group(1) if m else d.name
        groups.setdefault(tag, []).append(d.name)
    out = []
    for tag in sorted(groups):
        devs = sorted(groups[tag], key=lambda name: ("P2" in name, name))
        if len(devs) == 2:
            out.append((tag, devs))
    return out


def create(max_bytes: int, rank: int = 0, size: int = 2):
    """TP=2 transport for messages up to `max_bytes`, unconnected: exchange `info()` with the peer, then `connect`.
    The devices are the two with an IPv4 RoCE v2 GID. When a rank lacks exactly two, or has more than one cabled port
    (a ring, whose IPv4 port may lead to another Spark), both ranks probe for the port that reaches the peer and use
    its RoCE v1 GIDs."""
    gids = {d.name: roce_v2_ipv4_gid(d.name) for d in sorted(_SYSFS.iterdir()) if _port_active(d.name)}
    devices = [name for name, gid in gids.items() if gid is not None]
    ports = _physical_ports()
    probe = [None] * size
    dist.all_gather_object(probe, len(devices) != 2 or len(ports) > 1)
    if any(probe):  # every rank decides alike: the probe is collective
        adj = _probe_topology(rank, size, ports, roce_v1_gid)
        linked = [lp for lp in range(len(ports)) if any(r == 1 - rank for r, _ in adj.get((rank, lp), ()))]
        if not linked:
            raise RuntimeError("no ConnectX-7 port reaches the other Spark; set HIBANA_TP_ALLREDUCE=nccl to fall back to NCCL")
        devices = ports[linked[0]][1]
        gids = {d: roce_v1_gid(d) for d in devices}
    return _module().OneShot(devices, [gids[d] for d in devices], max_bytes)


def _probe_topology(rank: int, size: int, ports: list[tuple[str, list[str]]], gid_fn) -> dict[tuple[int, int], set[tuple[int, int]]]:
    """Exchange UD beacons across all ranks' ports to discover direct links and switched meshes."""
    primaries = [devs[0] for _, devs in ports]
    gids = [gid_fn(d) for d in primaries]
    all_have = [None] * size
    dist.all_gather_object(all_have, all(g is not None for g in gids) and len(primaries) > 0)
    if not all(all_have):
        return {}
    probe = _module().LinkProbe(primaries, gids)
    local_info = probe.info()  # [(qpn, gid_bytes, mtu), ...]
    all_infos = [None] * size
    dist.all_gather_object(all_infos, local_info)
    dist.barrier()
    for _ in range(3):
        for lp in range(len(primaries)):
            payload = (rank << 16) | lp
            for rr in range(size):
                if rr == rank:
                    continue
                for rp, (rqpn, rgid, _) in enumerate(all_infos[rr]):
                    probe.send_beacon(lp, rgid, rqpn, payload)
        time.sleep(0.002)
    dist.barrier()  # every rank has sent: the poll below only drains beacons already on the wire
    hits = probe.poll_beacons(40)
    local_adj: dict[int, set[tuple[int, int]]] = {lp: set() for lp in range(len(primaries))}
    for lp, payload in hits:
        local_adj[lp].add((int(payload >> 16), int(payload & 0xFFFF)))
    del probe
    gathered = [None] * size
    dist.all_gather_object(gathered, local_adj)
    adj: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for r in range(size):
        for lp, peers in gathered[r].items():
            adj[(r, lp)] = set(peers)
    return adj


def _find_mesh(size: int, adj: dict[tuple[int, int], set[tuple[int, int]]]) -> list[int] | None:
    """Return [port_idx_per_rank] if every rank has a port that reaches all other ranks bidirectionally."""
    if not adj:
        return None
    ports_by_rank: dict[int, list[int]] = {}
    for r, p in adj:
        ports_by_rank.setdefault(r, []).append(p)
    if len(ports_by_rank) != size:
        return None
    # Try matching port index p across ranks where each sees all other ranks.
    for p0 in sorted(ports_by_rank[0]):
        chosen = {0: p0}
        peers0 = adj[(0, p0)]
        for rr, rp in sorted(peers0):
            if rr != 0 and rr not in chosen and (0, p0) in adj.get((rr, rp), ()):
                chosen[rr] = rp
        if len(chosen) != size:
            continue
        ok = all(
            (r2, chosen[r2]) in adj.get((r1, chosen[r1]), ())
            for r1 in range(size) for r2 in range(size) if r1 != r2
        )
        if ok:
            return [chosen[r] for r in range(size)]
    return None


def _find_ring4(adj: dict[tuple[int, int], set[tuple[int, int]]]) -> tuple[list[int], dict[tuple[int, int], int]] | None:
    """Find a bidirectional 4-cycle [c0, c1, c2, c3] where each rank uses two distinct ports for its two neighbors.
    Returns (cycle, port_to[(rank, neighbor_rank)] = local_port_idx)."""
    # Collect symmetric point-to-point port links (r1, p1) <-> (r2, p2).
    links: dict[int, list[tuple[int, int, int]]] = {r: [] for r in range(4)}
    for (r1, p1), targets in adj.items():
        for r2, p2 in targets:
            if r1 != r2 and (r1, p1) in adj.get((r2, p2), ()):
                links[r1].append((p1, r2, p2))
    # Backtrack a cycle starting at rank 0.
    for p0_r, r1, p1_l in sorted(links[0]):
        for p1_r, r2, p2_l in sorted(links[r1]):
            if r2 in (0, r1) or p1_r == p1_l:
                continue
            for p2_r, r3, p3_l in sorted(links[r2]):
                if r3 in (0, r1, r2) or p2_r == p2_l:
                    continue
                for p3_r, r0, p0_l in sorted(links[r3]):
                    if r0 == 0 and p3_r != p3_l and p0_l != p0_r:
                        cycle = [0, r1, r2, r3]
                        port_to = {
                            (0, r1): p0_r, (r1, 0): p1_l,
                            (r1, r2): p1_r, (r2, r1): p2_l,
                            (r2, r3): p2_r, (r3, r2): p3_l,
                            (r3, 0): p3_r, (0, r3): p0_l,
                        }
                        return cycle, port_to
    return None


def create_group4(rank: int, size: int, max_bytes: int):
    """Auto-discover the 4-Spark RDMA topology (switched mesh or direct-cabled ring) and connect `Group4`."""
    assert size == 4
    ports = _physical_ports()
    if not ports:
        raise RuntimeError("no active ConnectX-7 RDMA ports found for TP=4")

    # 1. Probe RoCE v2 IPv4 first (covers switched/routed 200G fabrics).
    adj_v2 = _probe_topology(rank, size, ports, roce_v2_ipv4_gid)
    mesh_ports = _find_mesh(size, adj_v2)
    gid_fn = roce_v2_ipv4_gid
    ring = None
    if mesh_ports is None:
        # 2. Probe RoCE v1 L2 (covers direct-cabled 4-Spark rings with zero IPv4 config, and L2 switches).
        adj_v1 = _probe_topology(rank, size, ports, roce_v1_gid)
        gid_fn = roce_v1_gid
        mesh_ports = _find_mesh(size, adj_v1)
        if mesh_ports is None:
            ring = _find_ring4(adj_v1)

    if mesh_ports is not None:
        my_port = mesh_ports[rank]
        devs = ports[my_port][1]
        gids = [gid_fn(d) for d in devs]
        others = [r for r in range(4) if r != rank]
        region_of = {rank: 0, others[0]: 1, others[1]: 2, others[2]: 3}
        rank_order = [region_of[r] for r in range(4)]
        group = _module().Group4(0, devs, gids, rank_order, 0, max_bytes)
        infos = [None] * 4
        dist.all_gather_object(infos, group.info())
        peer_infos = [infos[p] for p in others]
        peer_qp_slots = []
        peer_recv_regions = []
        for p in others:
            p_others = [r for r in range(4) if r != p]
            slot = p_others.index(rank)
            peer_qp_slots.append(slot)
            peer_recv_regions.append(slot + 1)
        group.connect_mesh(peer_infos, peer_qp_slots, peer_recv_regions)
        dist.barrier()
        if rank == 0:
            print(f"RDMA TP=4: switched mesh ({'RoCE v2' if gid_fn is roce_v2_ipv4_gid else 'RoCE v1'})", flush=True)
        return group

    if ring is not None:
        cycle, port_to = ring
        pos = cycle.index(rank)
        left_rank = cycle[(pos + 3) % 4]
        right_rank = cycle[(pos + 1) % 4]
        opp_rank = cycle[(pos + 2) % 4]
        left_devs = ports[port_to[(rank, left_rank)]][1]
        right_devs = ports[port_to[(rank, right_rank)]][1]
        devs = [*left_devs, *right_devs]
        gids = [gid_fn(d) for d in devs]
        region_of = {rank: 0, left_rank: 1, right_rank: 2, opp_rank: 3}
        rank_order = [region_of[r] for r in range(4)]
        group = _module().Group4(1, devs, gids, rank_order, pos, max_bytes)
        infos = [None] * 4
        dist.all_gather_object(infos, group.info())
        group.connect_ring(infos[left_rank], infos[right_rank])
        dist.barrier()
        if rank == 0:
            print(f"RDMA TP=4: direct-cabled ring cycle {cycle} (RoCE v1)", flush=True)
        return group

    raise RuntimeError("could not discover a 4-Spark RDMA mesh or ring across the ConnectX-7 ports; "
                       "set HIBANA_TP_ALLREDUCE=nccl to fall back to NCCL")
