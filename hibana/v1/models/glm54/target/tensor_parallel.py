"""Four-way tensor parallelism for the GLM-5.4 low-latency workload.

Split the output heads and intermediate dimensions four ways. Keep the small
activation-producing projections on the roomiest host, leaving room for all
256 packed experts on each of the two hosts with less available memory.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.v1.models.glm54.target import attention, fabric
from hibana.v1.models.glm54.target.attention import LATENT, NOPE, ROPE, TOPK, VALUE, mla_backend, pack_mla, rmsnorm, run_mla, tables
from hibana.v1.models.glm54.draft import BLOCK_SIZE, DFlash2
from hibana.v1.models.glm54.target.indexer import Indexer
from hibana.v1.models.glm54.target.kernels.prefill_maps import group_maps
from hibana.v1.models.glm54.target.layer import Layer, blend, router, sub
from hibana.v1.models.glm54.target.layout import EXECUTIONS, LOOP_END, LOOP_START, PREFIX, TAPS
from hibana.v1.models.glm54.target.pipeline import Pipeline
from hibana.v1.models.glm54.target.projections import align
from hibana.v1.models.glm54.target.redistribute import (
    OUTPUT_RANK,
    PROJECTION_RANK,
    layer_shard,
    local_routing,
    query_parts,
    query_widths,
    scatter_experts,
    share,
)
from hibana.v1.models.glm54.target.replay import Position
from hibana.v1.models.glm54.target.staging import batches
from hibana.v1.models.glm54.target.weights import GIB, ShardReader, available, collective_memory_checks, require_memory
from hibana.v1.models.glm54.target.window import allocate_current, write_current

LOCAL_HEADS = 16
PREFILL_TILE = 512


class TPAttention:
    def __init__(self, p, capacity, i, primary, full):
        self.primary, self.full = primary, full
        self.indexer = None
        self.q_parts = query_parts()
        if self.q_parts > 1:
            self.qnorm = p["q_a_layernorm.weight"]
            if primary:
                self.q_slice = p["q_a_proj.weight"].split(query_widths(self.q_parts))[PROJECTION_RANK]
            else:
                self.q_slice = p.get("q_a_proj.weight")
        self.backend = mla_backend()
        query = os.environ.get("GLM54_PREFILL_QUERY", "pack")
        if query not in ("pack", "direct") or (query == "direct" and attention._PREFILL not in ("paired", "ptx")):
            raise ValueError("Expected GLM54_PREFILL_QUERY=pack or direct with paired or ptx prefill")
        self.reduce_fp32 = os.environ.get("GLM54_TP_O", "fp32") == "fp32"
        projection = os.environ.get("GLM54_ATTN_PROJ", "torch")
        if projection not in {"torch", "triton"}:
            raise ValueError("GLM54_ATTN_PROJ must be torch or triton")
        self.triton_projection = projection == "triton"
        if self.triton_projection and (not self.reduce_fp32 or os.environ.get("GLM54_LINEAR") != "aligned"):
            raise ValueError("Triton attention projections require aligned linear and FP32 reduction")
        if primary:
            self.wqa, self.wkv = p["q_a_proj.weight"], p["kv_a_proj_with_mqa.weight"]
            self.qnorm, self.knorm = p["q_a_layernorm.weight"], p["kv_a_layernorm.weight"]
            if full:
                self.indexer = Indexer(sub(p, "indexer."), capacity)
        self.wqb, self.wo = p["q_b_proj.weight"], p["o_proj.weight"]
        kvb = p["kv_b_proj.weight"].view(LOCAL_HEADS, NOPE + VALUE, LATENT)
        self.wkc, self.wvc = kvb.split((NOPE, VALUE), 1)
        self.prefix = self.wqb.new_empty(capacity, LATENT + ROPE)
        self.current = allocate_current(self.prefix) if LOOP_START <= i < LOOP_END else None
        _, self.cos, self.sin, _ = tables(capacity, self.wqb.device)

    def _kv(self, proj_input, cos, sin):
        latent, kpos = F.linear(proj_input, self.wkv)[: len(cos)].split((LATENT, ROPE), dim=-1)
        return pack_mla(rmsnorm(latent, self.knorm)[:, None], kpos[:, None], cos, sin)[:, 0]

    def local_qkv(self, proj_input, cos, sin):
        n = len(cos)
        if self.primary:
            q0 = rmsnorm(F.linear(proj_input, self.wqa)[:n], self.qnorm)
            kv_local = self._kv(proj_input, cos, sin)
            return torch.cat((q0, kv_local), -1)
        return proj_input.new_empty(n, 2048 + LATENT + ROPE)

    def project(self, x, cos, sin):
        n = len(x)
        proj_input = align(x)
        if self.q_parts > 1 and len(proj_input) == 8:
            # Project disjoint output rows. Gather Q and KV in one transfer,
            # then apply the full 2048-channel norm on each rank.
            from hibana.v1.models.glm54.draft.kernels import linear

            if self.q_parts == 3:
                # Exchange exactly one packet per rank. Rank 2 computes KV-A
                # concurrently with the other three ranks' Q-A slices.
                widths = query_widths(3)
                packet = x.new_empty(n, max(widths))
                if self.primary:
                    packet[:, : LATENT + ROPE].copy_(self._kv(proj_input, cos, sin))
                else:
                    part = linear(proj_input.contiguous(), self.q_slice, min_channels=512)
                    packet[:, : part.shape[1]].copy_(part[:n])
                values = fabric.all_gather(packet).view(n, 4, -1)
                q = torch.cat((values[:, 0], values[:, 1], values[:, 3, : widths[3]]), dim=1)
                return rmsnorm(q, self.qnorm), values[:, PROJECTION_RANK, : LATENT + ROPE]
            width = 2048 // self.q_parts
            packet = x.new_empty(n, width + LATENT + ROPE)
            if self.q_slice is not None:
                packet[:, :width].copy_(linear(proj_input.contiguous(), self.q_slice, min_channels=512)[:n])
            if self.primary:
                packet[:, width:].copy_(self._kv(proj_input, cos, sin))
            values = fabric.all_gather(packet).view(n, 4, -1)
            q = values[:, -self.q_parts :, :width].reshape(n, 2048)
            return rmsnorm(q, self.qnorm), values[:, PROJECTION_RANK, width:]
        packed = share(self.local_qkv(proj_input, cos, sin), PROJECTION_RANK)
        return packed.split((2048, LATENT + ROPE), dim=-1)

    def __call__(self, x, start, indices=None, *, cycle=0):
        n = len(x)
        replay = isinstance(start, Position)
        if replay:
            cos = self.cos.index_select(0, start.positions)
            sin = self.sin.index_select(0, start.positions)
            sparse = start.sparse
        else:
            cos, sin = self.cos[start : start + n], self.sin[start : start + n]
            sparse = start + n > TOPK
        q_norm, kv = self.project(x, cos, sin)
        self.write_kv(kv, start, cycle)
        if self.full and not cycle:
            if self.primary:
                if replay:
                    indices = self.indexer.forward_replay(
                        x, q_norm.contiguous(), start.cursor, sparse=sparse, limit=start.limit
                    )
                else:
                    indices = self.indexer.forward(x, q_norm.contiguous(), start)
            else:
                indices = None
            if sparse:
                if not self.primary:
                    indices = torch.empty(n, TOPK, dtype=torch.int32, device=x.device)
                indices = share(indices, PROJECTION_RANK)
        partial = self.partial(q_norm, cos, sin, start, cycle, indices)
        return self.reduce(partial, q_norm.dtype), indices

    def write_kv(self, kv, start, cycle):
        bank = self.current if cycle else self.prefix
        if cycle and len(bank) < len(self.prefix):
            write_current(bank, kv, start)
        elif isinstance(start, Position):
            bank.index_copy_(0, start.positions, kv)
        else:
            bank[start : start + len(kv)].copy_(kv)

    def partial(self, q_norm, cos, sin, start, cycle, indices):
        n = len(q_norm)
        narrow = self.triton_projection and n <= 8
        if narrow:
            from hibana.v1.models.glm54.target.kernels import attn_proj

            absorbed, q_pos = attn_proj.query(q_norm, self.wqb, self.wkc)
            query = pack_mla(absorbed[:n], q_pos[:n], cos, sin)
            del absorbed
        else:
            q = F.linear(align(q_norm), self.wqb).view(-1, LOCAL_HEADS, NOPE + ROPE)
            if (
                n == PREFILL_TILE
                and attention._PREFILL in ("paired", "ptx")
                and os.environ.get("GLM54_PREFILL_QUERY") == "direct"
            ):
                from hibana.v1.models.glm54.target.kernels.prefill_query import direct

                query = direct(q, self.wkc, cos, sin)
            else:
                q_base, q_pos = q.split((NOPE, ROPE), dim=-1)
                absorbed = torch.bmm(q_base.transpose(0, 1), self.wkc).transpose(0, 1)
                query = pack_mla(absorbed[:n], q_pos[:n], cos, sin)
                del absorbed
        context = run_mla(self.backend, query, self.prefix, self.current if cycle else None, indices, start)
        if narrow:
            return attn_proj.output(context, self.wvc, self.wo)
        values = self.expand_values(context)
        flat = values.reshape(-1, LOCAL_HEADS * VALUE)
        # Postpone rounding until the four partial outputs have been added.
        partial = (
            torch.mm(flat, self.wo.t(), out_dtype=torch.float32)
            if self.reduce_fp32
            else F.linear(flat, self.wo)
        )
        return partial[:n]

    def expand_values(self, context):
        """Expand the 16 compressed heads in the output projection's token order."""
        weight = self.wvc.transpose(1, 2)
        if len(context) == PREFILL_TILE and attention._PREFILL in ("paired", "ptx") and context.is_cuda:
            # Interleave the batch of heads while writing GEMM results so the
            # following reshape is a view. This avoids a 4 MiB transpose copy.
            values = context.new_empty(PREFILL_TILE, LOCAL_HEADS, VALUE)
            torch.bmm(context.transpose(0, 1), weight, out=values.transpose(0, 1))
            return values
        return torch.bmm(align(context).transpose(0, 1), weight).transpose(0, 1)

    def reduce(self, partial, dtype):
        if self.reduce_fp32 and dtype == torch.bfloat16:
            return fabric.sum_to_bf16(partial)
        return fabric.all_reduce(partial).to(dtype)


class TPLayer(Layer):
    def __init__(self, reader, i, capacity):
        self.i = i
        overlap = os.environ.get("GLM54_PREFILL_OVERLAP", "0")
        if overlap not in ("0", "1", "qkv", "qkv_norm"):
            raise ValueError("GLM54_PREFILL_OVERLAP must be 0, 1, qkv or qkv_norm")
        if overlap == "qkv_norm" and (
            os.environ.get("GLM54_PREFILL_ROUTER") != "simt" or not local_routing()
        ):
            raise ValueError("qkv_norm requires GLM54_PREFILL_ROUTER=simt and replicated routers")
        self.overlap = overlap != "0"
        params = layer_shard(reader, i)
        self.primary = fabric.rank() == PROJECTION_RANK
        full = i < 3 or i % 4 == 2
        self.pre = params["input_layernorm.weight"]
        self.post = params["post_attention_layernorm.weight"]
        self.attn = TPAttention(sub(params, "self_attn."), capacity, i, self.primary, full)
        mlp = sub(params, "mlp.")
        self.routed = None
        self.prefill_router = None
        prefill = os.environ.get("GLM54_PREFILL_ROUTER", "torch")
        if prefill not in ("torch", "simt"):
            raise ValueError("GLM54_PREFILL_ROUTER must be torch or simt")
        self.local_router = local_routing()
        from hibana.v1.models.glm54.target.kernels import ordered_router

        router_mode = os.environ.get("GLM54_ROUTER", "shared")
        self.ordered_router = router_mode == "ordered"
        self.packed_only = ordered_router.packed_only(
            router_mode, os.environ.get("GLM54_ROUTER_STORAGE", "full")
        )
        shared = os.environ.get("GLM54_SHARED_MLP", "torch")
        if shared not in ("torch", "triton"):
            raise ValueError("GLM54_SHARED_MLP must be torch or triton")
        self.triton_mlp = shared == "triton"
        if self.triton_mlp and os.environ.get("GLM54_LINEAR") != "aligned":
            raise ValueError("Triton shared experts require aligned linear")
        if i >= 3:
            if self.primary or self.local_router:
                self.router_weight = None if self.packed_only else mlp["gate.weight"].float()
                self.bias = mlp["gate.e_score_correction_bias"].float()
                if self.ordered_router:
                    self.packed_gate = ordered_router.pack(mlp["gate.weight"])
                    self.gate_scores = ordered_router.module().scores
                if prefill == "simt":
                    from hibana.v1.models.glm54.target.kernels.prefill_router import PrefillRouter

                    weight = self.packed_gate if self.packed_only else self.router_weight
                    self.prefill_router = PrefillRouter(self.post, weight, self.bias)
            mlp = sub(mlp, "shared_experts.")
        self.up, self.gate, self.down = (mlp[p + "_proj.weight"] for p in ("up", "gate", "down"))
        prefill_shared = os.environ.get("GLM54_PREFILL_SHARED", "0")
        if prefill_shared not in ("0", "1"):
            raise ValueError("GLM54_PREFILL_SHARED must be 0 or 1")
        self.prefill_gu = None
        if prefill_shared == "1":
            from hibana.v1.models.glm54.target.kernels.prefill_shared import pack

            self.prefill_gu, self.gate, self.up = pack(self.gate, self.up, self.down)

    @property
    def router_weight(self):
        """Keep FP32 available to the reference path even with packed-only storage."""
        if self._router_weight is not None:
            return self._router_weight
        from hibana.v1.models.glm54.target.kernels.ordered_router import unpack

        return unpack(self.packed_gate)

    @router_weight.setter
    def router_weight(self, weight):
        self._router_weight = weight

    def routes(self, x):
        # Every rank has the same residual after the attention reduction.
        # At decode widths the gate fits locally and the broadcast can be skipped.
        if self.local_router and len(x) <= 8:
            if self.ordered_router:
                from hibana.v1.models.glm54.target.kernels.gate import select

                return select(self.gate_scores(x.contiguous(), self.packed_gate), self.bias)
            return router(x, self.router_weight, self.bias)
        if self.primary:
            if len(x) == PREFILL_TILE and getattr(self, "prefill_router", None) is not None:
                ids, weights = self.prefill_router.select(x)
            else:
                ids, weights = router(x, self.router_weight, self.bias)
            selection = torch.cat((ids, weights.view(torch.int32)), -1)
        else:
            selection = torch.empty(len(x), 16, dtype=torch.int32, device=x.device)
        packed = share(selection, PROJECTION_RANK)
        ids, weights = packed.chunk(2, dim=-1)
        return ids.contiguous(), weights.contiguous().view(torch.float32)

    def mlp(self, x, *, routed=None):
        narrow = self.triton_mlp and len(x) <= 8
        if self.i < 3 and not narrow:
            return fabric.all_reduce(super().mlp(align(x))[: len(x)])
        if self.i >= 3 and routed is None:
            ids, weights = self.routes(x)
            routed = self.routed(x, ids, weights)
        if narrow:
            from hibana.v1.models.glm54.target.kernels import shared_mlp

            return fabric.all_reduce(shared_mlp.forward(x, self.gate, self.up, self.down, routed))
        return fabric.all_reduce(self.shared(x, routed))

    def shared(self, x, routed):
        if (
            len(x) == PREFILL_TILE
            and getattr(self, "prefill_gu", None) is not None
            and os.environ.get("GLM54_PREFILL_SHARED") == "1"
            and x.is_cuda
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and (routed is None or routed.is_contiguous())
        ):
            from hibana.v1.models.glm54.target.kernels.prefill_shared import forward

            return forward(x, self.prefill_gu, self.down, routed)
        h = align(x)
        shared = F.linear(F.silu(F.linear(h, self.gate)) * F.linear(h, self.up), self.down)[: len(x)]
        return shared if self.i < 3 else shared + routed

    def prefill(self, tiles, start, indices, *, cycle, lookahead=None):
        """Read each expert once per group while preserving attention and reduction shapes."""
        positions = range(start, start + len(tiles) * PREFILL_TILE, PREFILL_TILE)
        if getattr(self, "overlap", False):
            from hibana.v1.models.glm54.target.prefill_overlap import overlapped

            return overlapped(self, tiles, positions, indices, cycle, lookahead)
        if self.i < 3:
            dense = [self(x, pos, idx) for x, pos, idx in zip(tiles, positions, indices, strict=True)]
            values, selected = zip(*dense, strict=True)
            return list(values), list(selected)
        residuals, selected, inputs, ids, weights = [], [], [], [], []
        for x, pos, idx in zip(tiles, positions, indices, strict=True):
            out, keys = self.attn(rmsnorm(x, self.pre), pos, idx, cycle=cycle)
            residual = x + out
            h = rmsnorm(residual, self.post)
            experts, scales = self.routes(h)
            residuals.append(residual)
            selected.append(keys)
            inputs.append(h)
            ids.append(experts)
            weights.append(scales)
        # Rows are independent through the routed experts. Do not change
        # shared expert GEMMs or the all-reduce segmentation.
        joined = torch.cat(inputs)
        del inputs
        routed = self.routed(joined, torch.cat(ids), torch.cat(weights))
        results = [
            x + self.mlp(h, routed=y)
            for x, h, y in zip(residuals, joined.split(PREFILL_TILE), routed.split(PREFILL_TILE), strict=True)
        ]
        return results, selected


class TensorParallel(Pipeline):
    tensor_parallel = True
    prefill_tile = PREFILL_TILE

    def __init__(
        self,
        root: str | Path,
        capacity: int,
        *,
        dflash=True,
        device="cuda",
        resident_draft_embed=False,
        wait_for_weights=0,
        draft_dir: str | Path | None = None,
    ):
        if fabric.world_size() != 4:
            raise RuntimeError("TP4 requires four distributed ranks")
        self.capacity, self.rank, self.device = capacity, fabric.rank(), torch.device(device)
        self.dflash, self.draft = dflash, None
        self.layers, self.gates = {}, []
        t0 = time.monotonic()
        tma = os.environ.get("GLM54_PREFILL_TMA", "0")
        if tma not in ("0", "1") or (tma == "1" and os.environ.get("GLM54_PREFILL_MOE") != "grouped5"):
            raise ValueError("Expected GLM54_PREFILL_TMA=0 or 1 with the grouped5 prefill kernel")
        tma_up = os.environ.get("GLM54_PREFILL_TMA_UP", "0")
        if tma_up not in ("0", "1") or (tma_up == "1" and tma != "1"):
            raise ValueError("Expected GLM54_PREFILL_TMA_UP=0 or 1 with GLM54_PREFILL_TMA=1")
        early = os.environ.get("GLM54_PREFILL_EARLY", "0")
        if early not in ("0", "1") or (
            early == "1" and (tma != "1" or os.environ.get("GLM54_PREFILL_OVERLAP", "0") == "0")
        ):
            raise ValueError("Early MLP sums require TMA and overlapped prefill")
        values = os.environ.get("GLM54_PREFILL_VALUES", "triton")
        long_tiles = os.environ.get("GLM54_PREFILL_LONG", "ordered")
        if long_tiles not in ("ordered", "paired") or (
            long_tiles == "paired" and attention._PREFILL != "paired"
        ):
            raise ValueError("GLM54_PREFILL_LONG must be ordered or paired with GLM54_PREFILL=paired")
        scores = os.environ.get("GLM54_PREFILL_SCORES", "triton")
        stripes = os.environ.get("GLM54_PREFILL_STRIPES", "0")
        if stripes not in ("0", "1") or (
            stripes == "1"
            and (
                long_tiles != "paired"
                or scores != "split-shift"
                or values != "shared-block"
                or os.environ.get("GLM54_PREFILL_SOFTMAX") != "bf16"
            )
        ):
            raise ValueError(
                "GLM54_PREFILL_STRIPES must be 0 or 1. Enable long paired tiles, split-shift scores, "
                "shared-block values and BF16 probabilities for 1"
            )
        if scores not in ("triton", "split-shift") or (
            scores == "split-shift" and os.environ.get("GLM54_PREFILL") != "paired"
        ):
            raise ValueError("Expected GLM54_PREFILL_SCORES=triton or split-shift with paired prefill")
        if values not in ("triton", "shared", "shared-block"):
            raise ValueError("Expected GLM54_PREFILL_VALUES=triton, shared or shared-block")
        if values != "triton" and (
            os.environ.get("GLM54_PREFILL") != "paired" or os.environ.get("GLM54_PREFILL_SOFTMAX") != "bf16"
        ):
            raise ValueError("Shared values require paired attention with BF16 probabilities")
        if self.device.type == "cuda" and capacity > TOPK:
            # Compiling after the 100+ GiB shard is resident can exhaust
            # the Spark's shared CPU and GPU memory on the first prompt.
            prefill_mode = os.environ.get("GLM54_PREFILL", "default")
            if prefill_mode == "paired":
                from hibana.v1.models.glm54.target.kernels import pair_keys

                pair_keys.module()
                if values != "triton":
                    from hibana.v1.models.glm54.target.kernels import pair_values

                    pair_values.module()
            elif prefill_mode == "ptx":
                from hibana.v1.models.glm54.target.kernels import mla_prefill_ptx

                mla_prefill_ptx._module()
        root_path = Path(root)
        target_dir = root_path / "target" if (root_path / "target").is_dir() else root_path
        reader = ShardReader(target_dir, device)
        # The small gates and readout share the first file, present on every rank.
        for cycle in range(2):
            gate = f"loop_region_gate_1_{cycle}."
            self.gates.append((reader.get(gate + "weight"), reader.get(gate + "bias")))
        self._init_readout(reader)
        if self.rank == OUTPUT_RANK:
            self.embed = reader.get(
                PREFIX + "embed_tokens.weight", device=device if resident_draft_embed else "cpu"
            )
            if dflash:
                draft_path = Path(draft_dir) if draft_dir is not None else root_path / "draft"
                self.draft = DFlash2.load(draft_path, device)
        self._init_draft_workers()
        for layers, blocks in batches(reader, wait_for_weights):
            for i in layers:
                self.layers[i] = TPLayer(reader, i, capacity)
                if i % 10 == 0:
                    self._progress(t0, f"projection={i}")
            if layers:
                torch.cuda.empty_cache()
            with collective_memory_checks(fabric.control_group()):
                for group in blocks:
                    for i, experts in scatter_experts(reader, group).items():
                        self.layers[i].routed = experts
                    self._progress(t0, f"experts={group}")
        if len(self.layers) != 78 or any(self.layers[i].routed is None for i in range(3, 78)):
            raise RuntimeError("Incomplete TP4 checkpoint")
        self.layers = dict(sorted(self.layers.items()))
        reader.sync()
        del reader
        torch.cuda.empty_cache()
        with collective_memory_checks(fabric.control_group()):
            require_memory(0, reserve_gib=2.0)
        fabric.barrier()

    def _init_draft_workers(self):
        self.draft_workers = None
        parts = int(os.environ.get("GLM54_DRAFT_TP", "1"))
        compact = os.environ.get("GLM54_DRAFT_COMPACT", "0") == "1"
        if parts not in (1, 2, 4):
            raise ValueError("Expected GLM54_DRAFT_TP=1, 2 or 4")
        if compact and (
            not self.dflash
            or parts == 1
            or os.environ.get("GLM54_DRAFT") != "triton"
            or os.environ.get("GLM54_DRAFT_SHORT") != "1"
        ):
            raise ValueError("A compact draft needs DFlash2, two or four workers, Triton and short replay")
        if self.dflash and parts > 1:
            from hibana.v1.models.glm54.draft.parallel import DraftParallel

            self.draft_workers = DraftParallel(self.draft, parts, compact=compact)
        fc = os.environ.get("GLM54_DRAFT_FC", "1")
        if fc not in ("1", "4") or (
            fc == "4" and (not self.dflash or os.environ.get("GLM54_DRAFT") != "triton")
        ):
            raise ValueError("Expected GLM54_DRAFT_FC=1 or 4 with DFlash2 Triton replay")
        self.split_taps = fc == "4"
        if self.split_taps:
            from hibana.v1.models.glm54.draft.parallel import TapProjection

            self.tap_projection = TapProjection(self.draft)

    def _init_readout(self, reader):
        parts = int(os.environ.get("GLM54_HEAD", "1"))
        if parts not in (1, 2, 4):
            raise ValueError("Expected GLM54_HEAD=1, 2 or 4")
        self.readout = None
        if self.rank == OUTPUT_RANK:
            self.norm = reader.get(PREFIX + "norm.weight")
            if parts == 1:
                self.head = reader.get("lm_head.weight")
        if parts > 1:
            from hibana.v1.models.glm54.target.readout import Readout

            if self.rank != OUTPUT_RANK:
                self.norm = torch.empty(6144, dtype=torch.bfloat16, device=self.device)
            self.norm = share(self.norm, OUTPUT_RANK).clone()
            self.readout = Readout(reader, parts)

    def _progress(self, t0, phase):
        torch.cuda.synchronize()
        print(
            f"rank={self.rank} {phase} load_s={time.monotonic() - t0:.1f} "
            f"alloc={torch.cuda.memory_allocated() / GIB:.3f} GiB "
            f"reserved={torch.cuda.memory_reserved() / GIB:.3f} GiB "
            f"available={available() / GIB:.3f} GiB",
            flush=True,
        )

    def _embed(self, ids, start):
        if not isinstance(start, Position) and not 0 <= start < start + len(ids) <= self.capacity:
            raise ValueError("Invalid TP4 position")
        if self.rank == OUTPUT_RANK:
            x = start.embedding if isinstance(start, Position) else self.draft_embed(ids)
        else:
            x = torch.empty(len(ids), 6144, device=self.device, dtype=torch.bfloat16)
        return share(x, OUTPUT_RANK)

    def _layers(self, x, start, *, project=False, grouped=False, skip_taps=0):
        paired, indices, taps = {}, [None] * len(x) if grouped else None, {}
        if grouped:
            options = {}
            mode = os.environ.get("GLM54_PREFILL_OVERLAP")
            if mode in ("qkv", "qkv_norm") and getattr(self.layers[0], "overlap", False):
                from hibana.v1.models.glm54.target.prefill_overlap import Lookahead

                options["lookahead"] = Lookahead(self.layers, normalize=mode == "qkv_norm")
        for depth, i in enumerate(EXECUTIONS):
            later = LOOP_END <= depth < LOOP_END + LOOP_END - LOOP_START
            if i == LOOP_START:
                base = x
            if self.dflash and depth in TAPS and (self.rank == OUTPUT_RANK or project):
                taps[depth] = x[skip_taps:] if skip_taps else x
            if later:
                # A full 16K selection is 128 MiB. Free each selection
                # after its last reader, before accumulating draft taps.
                indices = paired.pop(i)
            if grouped:
                x, indices = self.layers[i].prefill(x, start, indices, cycle=int(later), **options)
            else:
                x, indices = self.layers[i](x, start, indices, cycle=int(later))
            if not later and LOOP_START <= i < LOOP_END:
                paired[i] = indices
            if i == LOOP_END - 1:
                gate = self.gates[int(later)]
                if grouped:
                    x = [blend(b, y, gate) for b, y in zip(base, x, strict=True)]
                else:
                    x = blend(base, x, gate)
                del base
        if self.dflash and (self.rank == OUTPUT_RANK or project):
            taps[106] = x[skip_taps:] if skip_taps else x
        return x, taps

    def prefill(self, ids, start):
        """Advance only the prompt caches. The final prompt prediction is a separate call."""
        tiles, extra = divmod(len(ids), PREFILL_TILE)
        if tiles < 2 or 0 < extra <= BLOCK_SIZE:
            raise ValueError("Need at least two whole tiles and no verifier-sized remainder")
        skip = 0
        if self.draft is not None:
            # A proposal can only follow the complete group. Retain whole tiles
            # covering the draft's history and its extra verification block.
            keep = (self.draft.capacity + PREFILL_TILE - 1) // PREFILL_TILE
            skip = max(0, tiles - keep)
        with group_maps():
            output, taps = self._layers(
                self._embed(ids, start).split(PREFILL_TILE), start, grouped=True, skip_taps=skip
            )
        del output  # Drop the full final layer before projecting its retained tiles.
        if skip:
            full = {k: v[:-1] for k, v in taps.items()} if extra else taps
            self.draft.ingest_tail(full, start, start + tiles * PREFILL_TILE)
            if extra:
                self.draft.ingest({k: taps[k][-1] for k in TAPS}, start + tiles * PREFILL_TILE)
        elif self.draft is not None:
            for j in range(tiles + bool(extra)):
                self.draft.ingest({k: taps[k][j] for k in TAPS}, start + j * PREFILL_TILE)

    def forward(self, ids, start, *, last_only=False):
        x = self._embed(ids, start)
        # Only use the sharded FC during speculative verification. Prompt
        # ingestion and one-row calibration retain the complete tap history.
        project = (
            self.dflash
            and getattr(self, "split_taps", False)
            and not last_only
            and 1 < len(ids) <= BLOCK_SIZE
        )
        x, taps = self._layers(x, start, project=project)
        selected = x[-1:] if last_only else x
        if self.readout is not None:
            next_ids = self.readout.greedy(rmsnorm(selected, self.norm))
        elif self.rank == OUTPUT_RANK:
            next_ids = self.greedy(selected)
        if project:
            taps = self.tap_projection(taps)
        if self.rank == OUTPUT_RANK:
            return next_ids, taps
        return None
