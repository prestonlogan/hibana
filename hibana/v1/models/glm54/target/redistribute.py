"""Build TP4 weights directly from the four PP checkpoint directories.

Read each expert once on the machine with its source file. Exchange one packed
matrix or scale array per source rank over the four-way Hibana gather, then
store only the local quarter of each. No second on-disk checkpoint is needed.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, closing

import torch
from safetensors import safe_open
from torch import distributed as dist

from hibana.v1.models.glm54.target import fabric, read_ahead
from hibana.v1.models.glm54.target.layout import BOUNDS, PREFIX
from hibana.v1.models.glm54.target.weights import interleave, require_memory

PROJECTION_RANK = 2
OUTPUT_RANK = 3
WORLD = 4


def collect(x):
    """Treat every element as bytes, including E4M3 scales."""
    packed = x.contiguous().reshape(-1).view(torch.uint8)
    return fabric.all_gather(packed).view(x.dtype).view(WORLD, *x.shape)


def share(x, src):
    """Broadcast a contiguous tensor on the RoCE ring even for prefill rows."""
    return fabric.share(x, src)


def _metadata(values, src):
    # Initialization only. Workers receive the exact parameter shapes from
    # the physical owner and do not need the source files on their SSDs.
    with torch.inference_mode(False):
        packet = [values]
        dist.broadcast_object_list(packet, src=src, group=fabric.control_group())
        return packet[0]


def _send_parameter(tensor, src):
    flat = tensor.reshape(-1).view(torch.uint8)
    # Keep the gather workspace bounded even for the large output projection.
    for start in range(0, flat.numel(), 8 << 20):
        piece = flat[start : start + (8 << 20)]
        gathered = share(piece, src)
        if fabric.rank() != src:
            piece.copy_(gathered)
    return tensor


def _sharding(key):
    if key.startswith(("self_attn.indexer.", "self_attn.q_a_", "self_attn.kv_a_", "mlp.gate.")):
        return "primary"
    if key in {"input_layernorm.weight", "post_attention_layernorm.weight"}:
        return "all"
    if key.endswith(("q_b_proj.weight", "kv_b_proj.weight", "gate_proj.weight", "up_proj.weight")):
        return 0
    if key.endswith(("o_proj.weight", "down_proj.weight")):
        return 1
    raise ValueError(f"Unrecognized GLM projection {key}")


def query_parts():
    value = int(os.environ.get("GLM54_Q_TP", "1"))
    if value not in (1, 2, 3, 4):
        raise ValueError("Expected GLM54_Q_TP=1, 2, 3 or 4")
    return value


def local_routing():
    mode = os.environ.get("GLM54_ROUTER", "shared")
    if mode not in ("shared", "local", "ordered"):
        raise ValueError("Expected GLM54_ROUTER=shared, local or ordered")
    if mode == "ordered" and (
        os.environ.get("GLM54_LINEAR") != "aligned" or os.environ.get("GLM54_GATE") != "triton"
    ):
        raise ValueError("Ordered routing requires GLM54_LINEAR=aligned and GLM54_GATE=triton")
    return mode != "shared"


def query_widths(parts):
    # With three workers, rank 2 projects only the 576 KV channels.
    # Give each query worker a whole number of 16-channel tensor-core tiles.
    if parts == 3:
        return (688, 688, 0, 672)
    return (0,) * (WORLD - parts) + (2048 // parts,) * parts


def layer_shard(reader, i):
    """Split attention by head and each dense/shared MLP by intermediate neuron."""
    r = fabric.rank()
    src = next(k for k in range(WORLD) if BOUNDS[k] <= i < BOUNDS[k + 1])
    p = reader.layer(i) if r == src else {}
    spec = _metadata([(k, list(t.shape), t.dtype) for k, t in sorted(p.items())], src)
    out = {}
    qparts = query_parts()
    replicate_router = local_routing()
    for key, shape, dtype in spec:
        mode = _sharding(key)
        if replicate_router and key.startswith("mlp.gate."):
            mode = "all"
        if qparts > 1 and key == "self_attn.q_a_proj.weight":
            mode = "query"
        if qparts > 1 and key == "self_attn.q_a_layernorm.weight":
            mode = "all"
        if mode == "primary" and src == PROJECTION_RANK:
            if r == src:
                out[key] = p.pop(key)
            continue
        local = p.pop(key) if r == src else torch.empty(shape, dtype=dtype, device=reader.device)
        tensor = _send_parameter(local, src)
        if mode == "query":
            # Keep the primary path for prefill and for the control arm.
            if r == PROJECTION_RANK:
                out[key] = tensor
            elif query_widths(qparts)[r]:
                out[key] = tensor.split(query_widths(qparts))[r].clone()
        elif mode == "all" or (mode == "primary" and r == PROJECTION_RANK):
            out[key] = tensor
        elif isinstance(mode, int):
            # A contiguous row view can retain an entire matrix. Force a copy.
            out[key] = tensor.chunk(WORLD, dim=mode)[r].clone(memory_format=torch.contiguous_format)
        del tensor, local
    return out


def _calibration(files, reader, prefix):
    s = torch.empty(2, 3, 256, dtype=torch.float32)
    for slot, proj in enumerate(("up_proj", "gate_proj", "down_proj")):
        for expert in range(256):
            for kind, field in enumerate(("weight_scale_2", "input_scale")):
                name = f"{prefix}{expert}.{proj}.{field}"
                s[kind, slot, expert] = files[reader.files[name]].get_tensor(name).reshape(())
    if not torch.isfinite(s).all() or not (s > 0).all() or not torch.equal(s[0, 0], s[0, 1]):
        raise ValueError(f"Bad NVFP4 scales for {prefix}")
    g, x = s.unbind()
    a, b = x[:2].amax(), x[2].amax()
    return torch.cat((g[0] * a, g[2] * b, a.reciprocal()[None], b.reciprocal()[None])).to(reader.device)


def _allocate(device):
    return (
        torch.empty((256, 1024, 3072), dtype=torch.uint8, device=device),
        torch.empty((256, 1024, 96), dtype=torch.int32, device=device),
        torch.empty((256, 6144, 256), dtype=torch.uint8, device=device),
        torch.empty((256, 6144, 8), dtype=torch.int32, device=device),
    )


def _receive(array, projection, scale, rank, joined, expert):
    w13, s13, w2, s2 = array
    if projection == "down_proj":
        src = joined.chunk(WORLD, dim=1)[rank]
        destination = s2[expert] if scale else w2[expert]
    else:
        lo = 512 if projection == "gate_proj" else 0
        src = joined.chunk(WORLD, dim=0)[rank]
        destination = (s13 if scale else w13)[expert, lo : lo + 512]
    destination.copy_(interleave(src) if scale else src)


def expert_slices(i, rank, paired):
    """Which of the four 512-wide projections live on this GPU for layer i."""
    if paired == "r3":
        if i == 3:
            if rank == 0:
                return ()
            if rank == 3:
                return (3, 0)
        return (rank,)
    if paired not in (0, 1, 2):
        raise ValueError("Expected GLM54_PAIRED_EXPERT_LAYERS=0, 1, 2 or r3")
    if 3 <= i < 3 + paired:
        if os.environ.get("GLM54_PAIRED_1HOP", "0") == "1":
            return (rank, 3 - rank) if rank >= 2 else ()
        return (rank, rank - 2) if rank >= 2 else ()
    return (rank,)


def _paired_setting():
    raw = os.environ.get("GLM54_PAIRED_EXPERT_LAYERS", "0")
    return "r3" if raw == "r3" else int(raw)


def scatter_experts(reader, layers):
    """A group holds at most one physical source layer from each host."""
    from hibana.v1.models.glm54.target.moe import PairedRouted, Routed

    rank = fabric.rank()
    if len(layers) != WORLD:
        raise ValueError("Expected four physical source IDs")
    active = [(s, i) for s, i in enumerate(layers) if i is not None]
    paired = _paired_setting()
    slots = {i: expert_slices(i, rank, paired) for _, i in active}
    local = layers[rank]
    ahead = read_ahead.enabled() and local is not None
    staging = read_ahead.STAGING_BYTES if ahead else 0
    require_memory(sum(map(len, slots.values())) * (1296 << 20) + staging)
    target = {(i, s): _allocate(reader.device) for _, i in active for s in slots[i]}
    prefix = f"{PREFIX}layers.{local}.mlp.experts."
    paths = set()
    if local is not None:
        names = [k for k in reader.by_layer[local] if k.startswith(prefix)]
        if len(names) != 3072:
            raise ValueError(f"No packed experts for layer {local}")
        paths.update(reader.files[key] for key in names)
    with ExitStack() as stack:
        files = {
            f: stack.enter_context(safe_open(reader.path / f, framework="pt", device="cpu")) for f in paths
        }
        calib = _calibration(files, reader, prefix) if paths else torch.zeros(514, device=reader.device)
        global_scales = collect(calib)
        sources = stack.enter_context(closing(read_ahead.sources(reader, files, prefix, ahead)))
        for item, source in sources:
            incoming = collect(source)
            for owner, i in active:
                for s in slots[i]:
                    _receive(target[i, s], item.projection, item.scale, s, incoming[owner], item.expert)
            del source, incoming
        torch.cuda.synchronize()
    for f in paths:
        with (reader.path / f).open("rb") as fd:
            os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    output = {}
    for owner, i in active:
        row = global_scales[owner]
        blocks = tuple(Routed(*target[i, s], row[:256], row[256:512], row[512], row[513]) for s in slots[i])
        if paired == "r3" and i == 3:
            output[i] = PairedRouted(rank, blocks, partner=3 if rank == 0 else (0 if rank == 3 else -1))
        else:
            output[i] = blocks[0] if len(blocks) == 1 else PairedRouted(rank, blocks)
    return output


def groups():
    for j in range(19):
        yield tuple(i + j if i + j < stop else None for i, stop in zip((3, 21, 40, 59), BOUNDS[1:]))
