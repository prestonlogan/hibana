"""The target: 40 blocks over a three-stream residual, the vision tower and the output head."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.cache.ledger import check_load_headroom
from hibana.engine.config import current
from hibana.engine.context import ForwardContext
from hibana.engine.contracts import ForwardResult
from hibana.v1.models.nemochonk.target.attention import Attention
from hibana.v1.models.nemochonk.target.config import NUM_RESIDUAL_STREAMS, STOP_TOKENS, WIDE_RESIDUAL_MAX_FORGET, BlockSpec, blocks
from hibana.v1.models.nemochonk.target.extras import Extras
from hibana.v1.models.nemochonk.target.gdp import DeltaProduct
from hibana.v1.models.nemochonk.target.linear import Bf16Linear, requantized_identity
from hibana.v1.models.nemochonk.target.moe import DenseFfn, Moe
from hibana.v1.models.nemochonk.target.vision import VISION_BYTES, NemochonkVision
from hibana.v1.models.nemochonk.target.weights import Weights
from hibana.v1.models.nemochonk.target.wide_residual import Connection

OVERLAP_ROWS = 16  # up to this many rows, the routed experts run beside the mixer; a prompt batch fills the GPU alone


class Block:
    def __init__(self, w: Weights, spec: BlockSpec, target, device: torch.device, beside: torch.cuda.Stream):
        self.eps, self.beside = target.rms_norm_eps, beside
        load = lambda name: w.get(name).to(device).contiguous()  # noqa: E731
        connect = lambda name: Connection(w, name, device, WIDE_RESIDUAL_MAX_FORGET)  # noqa: E731
        prefix = f"layers.{spec.mixer}"
        self.mixed = connect(f"{prefix}.attention_connection")
        self.mixer = (Attention if spec.attention else DeltaProduct)(w, f"{prefix}.attention", spec.index, device, target)
        self.reads = [(self.mixed.read_logit, load(f"{prefix}.attention_norm.weight"))]  # what the block reads at its start
        self.ffn = self.routed = None
        if spec.ffn != "none":
            prefix = f"layers.{spec.ffn_layer}"
            self.fed = connect(f"{prefix}.ffn_connection")
            self.ffn_reads = [(self.fed.read_logit, load(f"{prefix}.ffn_norm.weight"))]
            if spec.ffn == "dense":
                self.ffn = self.dense = DenseFfn(w, f"{prefix}.ffn.ffn", device)
            else:
                self.ffn = moe = Moe(w, prefix, device, target)
                self.dense, self.routed = moe.shared, moe.routed
                self.reads.append((load(f"{prefix}.shortcut_moe_reader.read_logit").float(), moe.shortcut_norm))

    @property
    def bytes(self) -> int:
        return self.mixer.bytes + (self.ffn.bytes if self.ffn is not None else 0)

    def forward(self, streams: torch.Tensor, inputs: list[torch.Tensor], next_reads, ctx: ForwardContext):
        """`inputs`: the normed rows of `reads`. Returns the residual and the normed rows of `next_reads`."""
        inplace = not ctx.capture
        beside = self.routed is not None and streams.shape[0] <= OVERLAP_ROWS
        update = None
        if beside:
            main = torch.cuda.current_stream()
            self.beside.wait_stream(main)
            with torch.cuda.stream(self.beside):
                update = self.routed(inputs[1])
        mixed = self.mixer.forward(inputs[0], ctx)
        if self.ffn is None:
            return self.mixed.write_and_read(streams, mixed, next_reads, self.eps, inplace=inplace)
        streams, (x,) = self.mixed.write_and_read(streams, mixed, self.ffn_reads, self.eps, inplace=inplace)
        dense = self.dense(x)
        if self.routed is None:
            return self.fed.write_and_read(streams, dense, next_reads, self.eps, inplace=inplace)
        if beside:
            main.wait_stream(self.beside)
        else:
            update = self.routed(inputs[1])
        return self.fed.write_and_read(streams, update, next_reads, self.eps, extra=dense, inplace=inplace)


class NemoChonk:
    eos = STOP_TOKENS[0]

    def __init__(self, snap: Path, target, device: torch.device | str = "cuda", log=print):
        started = time.perf_counter()
        self.target = self.full_target = target
        self.device = device = torch.device(device)
        cfg = target.load_model_config(snap)
        check_load_headroom(target.weight_load_peak_bytes + (VISION_BYTES if current().vision else 0))
        specs = blocks(cfg["hybrid_layer_pattern"])
        # the prefix cache's records hold K/V and recurrent state as this engine's kernels and copies compute them
        self.arithmetic_identity = {"engine": "v1", "requantized": requantized_identity()}
        beside = torch.cuda.Stream(device)
        w = Weights(snap)
        try:
            self.embed = w.get("tok_embeddings.weight").to(device).contiguous()
            self.lm_head = Bf16Linear.load(w, ["output.weight"], device).add_first_pass()
            self.final_reads = [(w.get("wide_residual_readout.read_logit").to(device).float().contiguous(),
                                 w.get("norm.weight").to(device).contiguous())]
            self.blocks = []
            for spec in specs:
                self.blocks.append(Block(w, spec, target, device, beside))
                w.close()
                if log and (spec.index + 1) % 8 == 0:
                    log(f"loaded block {spec.index + 1}/{len(specs)} ({time.perf_counter() - started:.1f}s)")
            self.vision = NemochonkVision(w, cfg, self.embed, device) if current().vision else None
        finally:
            w.close()
        torch.cuda.synchronize()
        if log:
            log(f"{target.name} loaded in {time.perf_counter() - started:.1f}s ({self.bytes / 2**30:.2f} GiB weights)")

    @property
    def bytes(self) -> int:
        return (self.embed.numel() * 2 + self.lm_head.bytes + sum(b.bytes for b in self.blocks)
                + (VISION_BYTES if self.vision is not None else 0))

    def register_pages(self, kv_pool) -> None:
        for block in self.blocks:
            if isinstance(block.mixer, Attention):
                block.mixer.indexer.register(kv_pool)

    def register_state(self, state_pool) -> None:
        """Nothing beyond the pool's own recurrent and convolution state."""

    def forward_extras(self) -> Extras:
        return Extras(self)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, ctx: ForwardContext) -> ForwardResult:
        x = F.embedding(input_ids, self.embed)
        if ctx.media_rows is not None:
            x[ctx.media_rows] = ctx.media_embeds.to(x.dtype)
        streams = x.repeat(1, NUM_RESIDUAL_STREAMS)
        wanted, features, layers = set(ctx.feature_request.layers), {}, []
        inputs = self.blocks[0].mixed.read(streams, self.blocks[0].reads, self.target.rms_norm_eps)
        for i, (block, following) in enumerate(zip(self.blocks, [*(b.reads for b in self.blocks[1:]), self.final_reads])):
            streams, inputs = block.forward(streams, inputs, following, ctx)
            if i in wanted:
                features[i] = streams[:, :self.target.hidden_size].clone()
            if ctx.capture:
                layers.append((streams.clone(), None))
        out: ForwardResult = {"norm": inputs[0]}
        if wanted:
            out["features"] = features
        if ctx.capture:
            out["layers"] = layers
        return out

    @torch.inference_mode()
    def logits(self, norm: torch.Tensor) -> torch.Tensor:
        """BF16. Up to `linear.HEAD_ROWS` rows hold the 256 candidates of the head's first pass and -inf elsewhere."""
        return self.lm_head(norm)
