"""Inference-only GLM-5.4 DFlash2, using PyTorch and the target embedding/head.

The model equations follow the DFlash2 implementations in SGLang (Apache-2.0)
and Hibana (Apache-2.0). See docs/draft.md for the reference revisions.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from hibana.v1.models.glm54.target.layout import TAPS as TAP_IDS

BLOCK_SIZE = 8
MASK_TOKEN = 154856
WINDOW = 2048
Projection = Tensor | Callable[[Tensor], Tensor]


def replay_enabled(mode: str, end: int) -> bool:
    """True when the requested proposal path can use an eight-row CUDA graph."""
    if end >= WINDOW - 1:
        return mode in ("graph", "triton")
    return mode == "triton" and end > 0 and os.environ.get("GLM54_DRAFT_SHORT", "0") == "1"


def _validate_config(cfg: dict) -> None:
    # This is the Speculators export. The nested Qwen config alone loses the
    # tap order, anchor convention, convolution and selector parameters.
    expected = {
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": list(TAP_IDS),
        "sample_from_anchor": False,
        "mask_token_id": MASK_TOKEN,
        "block_size": BLOCK_SIZE,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "selector_rank": 256,
        "selector_top_k": 16,
        "sliding_window_non_causal": True,
        "draft_vocab_size": 154880,
    }
    layer = {
        "head_dim": 64,
        "hidden_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 96,
        "num_key_value_heads": 12,
        "intermediate_size": 12288,
        "hidden_act": "silu",
        "rope_parameters": {"rope_theta": 8000000.0, "rope_type": "default"},
        "sliding_window": WINDOW,
        "layer_types": ["sliding_attention"] * 5,
        "vocab_size": 154880,
        "rms_norm_eps": 1e-5,
    }
    for config, fields in ((cfg, expected), (cfg["transformer_layer_config"], layer)):
        for key, value in fields.items():
            if config.get(key) != value:
                raise ValueError(
                    f"Incompatible GLM-5.4 DFlash2 {key}={config.get(key)!r}, expected {value!r}"
                )


def _weight_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    t = cfg["transformer_layer_config"]
    h, r, v = t["hidden_size"], cfg["selector_rank"], t["vocab_size"]
    d, m = t["head_dim"], t["intermediate_size"]
    k, q = d * t["num_key_value_heads"], d * t["num_attention_heads"]
    shapes = {
        "fc.weight": (h, h * len(TAP_IDS)),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (r, h),
        "candidate_selector.predecessor_codebook": (v, r),
        "candidate_selector.successor_codebook": (v, r),
    }
    for layer in range(t["num_hidden_layers"]):
        p = f"layers.{layer}."
        for name in ("attention_conv.", "mlp_conv."):
            shapes[p + name + "base_kernel"] = (2, 2, h)
            shapes[p + name + "kernel_projection.weight"] = (4 * (h // cfg["conv_group_size"]), h)
        shapes[p + "input_layernorm.weight"] = (h,)
        shapes[p + "post_attention_layernorm.weight"] = (h,)
        shapes[p + "mlp.down_proj.weight"] = (h, m)
        shapes[p + "mlp.up_proj.weight"] = (m, h)
        shapes[p + "mlp.gate_proj.weight"] = (m, h)
        shapes[p + "self_attn.q_norm.weight"] = (d,)
        shapes[p + "self_attn.k_norm.weight"] = (d,)
        shapes[p + "self_attn.q_proj.weight"] = (q, h)
        shapes[p + "self_attn.o_proj.weight"] = (h, q)
        shapes[p + "self_attn.k_proj.weight"] = (k, h)
        shapes[p + "self_attn.v_proj.weight"] = (k, h)
    return shapes


def _conv(x: Tensor, delta: Tensor, base: Tensor, residual: Tensor | None = None) -> Tensor:
    """One block. The predecessor of its anchor contributes zero."""
    grouped = x.reshape(len(x), delta.shape[-1], -1).float()
    params = base.float().reshape(1, 2, *grouped.shape[1:]) + delta.float().unsqueeze(-1)
    prev = F.pad(grouped[:-1], (0, 0, 0, 0, 1, 0))
    out = grouped * params[:, 0] + prev * params[:, 1]
    out = out.flatten(1).to(x.dtype)
    return out if residual is None else residual + out


def greedy_path(candidates: Tensor, scores: Tensor, *, confidence=False) -> Tensor | tuple[Tensor, Tensor]:
    """Follow the selected predecessor at every slot without a CPU round trip."""
    transitions = scores.argmax(-1)
    index = transitions[0, 0:1]
    path = [index]
    for table in transitions[1:].unbind(0):
        index = table.gather(0, index)
        path.append(index)
    chosen = torch.stack(path)
    tokens = candidates.gather(1, chosen).squeeze(1)
    if not confidence:
        return tokens
    # Use the top-16 distribution conditioned on the actual selected predecessor.
    # This estimates the value of extra verification rows. The target remains
    # the only authority on whether to commit any of these candidates.
    prev = torch.cat((torch.zeros_like(chosen[:1]), chosen[:-1]))
    conditional = scores.gather(1, prev[:, :, None].expand(-1, 1, scores.size(-1)))[:, 0]
    probs = conditional.softmax(-1).gather(1, chosen)[:, 0]
    return tokens, probs.cumprod(0)


def proposal_logits(hidden: Tensor, weight: Tensor, *, mode: str | None = None) -> Tensor:
    """Project normalized draft rows onto a full or vocabulary-sharded LM head.

    Workers without a draft model can use the same projection as the drafting
    rank. Concatenate their outputs in vocabulary order before selection.
    """
    if mode is None:
        mode = os.environ.get("GLM54_DRAFT", "eager")
    if mode == "triton" and hidden.is_cuda:
        from hibana.v1.models.glm54.draft.kernels import linear

        return linear(hidden, weight)
    if mode not in ("eager", "graph", "triton"):
        raise ValueError(f"Unknown GLM54_DRAFT mode {mode!r}")
    return F.linear(hidden, weight)


class DFlash2:
    """Single stream of committed context. propose() never commits draft KV."""

    @classmethod
    def load(cls, directory: str | Path, device: str | torch.device = "cuda") -> DFlash2:
        from safetensors import safe_open

        directory = Path(directory)
        cfg = json.loads((directory / "config.json").read_text())
        _validate_config(cfg)
        shapes = _weight_shapes(cfg)
        weights = {}
        with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as src:
            mismatch = set(shapes).symmetric_difference(src.keys())
            if mismatch:
                raise ValueError(f"Unexpected or missing DFlash2 tensors {sorted(mismatch)}")
            for key, shape in shapes.items():
                value = src.get_tensor(key)
                if value.shape != shape or value.dtype != torch.bfloat16:
                    raise ValueError(f"{key} expected BF16 {shape}, got {value.dtype} {value.shape}")
                # Stage one tensor at a time. On GB10 a direct mmap to CUDA copy
                # faults in every page through the GPU transfer path.
                weights[key] = value.clone().to(device)
        model = cls(cfg, weights)
        model._set_mode(os.environ.get("GLM54_DRAFT", "eager"))
        return model

    def _set_mode(self, mode: str) -> None:
        if mode not in ("eager", "graph", "triton"):
            raise ValueError(f"Unknown GLM54_DRAFT mode {mode!r}")
        self._replay = None
        if mode != "eager" and self.device.type == "cuda":
            from hibana.v1.models.glm54.draft.dflash2_graphs import Replay

            self._replay = Replay(self, mode)

    def __init__(self, config: dict, weights: dict[str, Tensor]):
        self.config, self.weights = config, weights
        self._replay = None
        cfg = config["transformer_layer_config"]
        self.device = weights["fc.weight"].device
        self.dtype = weights["fc.weight"].dtype
        self.hidden = cfg["hidden_size"]
        self.head_dim = cfg["head_dim"]
        self.heads, self.kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.layers = cfg["num_hidden_layers"]
        self.eps = cfg["rms_norm_eps"]
        self.groups = self.hidden // config["conv_group_size"]
        self.top_k = config["selector_top_k"]
        self.vocab = cfg["vocab_size"]
        self.mask_token = config["mask_token_id"]
        self.max_position = cfg["max_position_embeddings"]
        self.history = cfg["sliding_window"] - 1
        self.capacity = self.history + BLOCK_SIZE  # one verify block of rollback
        self._cache = torch.empty(
            self.layers,
            2,
            self.capacity,
            self.kv_heads,
            self.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        theta = cfg["rope_parameters"]["rope_theta"]
        i = torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
        self._freq = 1.0 / (theta ** (i / self.head_dim))
        self.sharded = False
        self.reset()

    def reset(self) -> None:
        self.end = self._oldest = 0

    def truncate(self, end: int) -> None:
        """Discard verified rows after end. restore() handles longer rewinds."""
        if not 0 <= end <= self.end or max(0, end - self.history) < self._oldest:
            raise ValueError(f"Cannot truncate {self.end} to {end}, retained KV starts at {self._oldest}")
        self.end = end

    def _slots(self, start: int, stop: int) -> Tensor:
        return torch.arange(start, stop, device=self.device) % self.capacity

    @torch.inference_mode()
    def snapshot(self, device: str | torch.device | None = None) -> dict:
        """Independent chronological KV for restoring a cached prompt."""
        kv = self._cache.index_select(2, self._slots(self._oldest, self.end))
        return {"end": self.end, "kv": kv if device is None else kv.to(device)}

    @torch.inference_mode()
    def restore(self, state: Mapping) -> None:
        end, kv = state["end"], state["kv"]
        if not isinstance(end, int) or not 0 <= end <= self.max_position:
            raise ValueError("Bad DFlash2 snapshot position")
        shape = list(self._cache.shape)
        shape[2] = kv.shape[2] if kv.ndim == 5 else -1
        if (
            kv.dtype != self.dtype
            or tuple(kv.shape) != tuple(shape)
            or not min(end, self.history) <= shape[2] <= min(end, self.capacity)
        ):
            raise ValueError("Bad DFlash2 snapshot KV")
        oldest = end - shape[2]
        self._cache.index_copy_(2, self._slots(oldest, end), kv.to(self.device))
        self._oldest, self.end = oldest, end

    def _norm(self, x: Tensor, key: str) -> Tensor:
        y = x.float()
        scale = torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * scale * self.weights[key].float()).to(x.dtype)

    def _angles(self, start: int, end: int) -> tuple[Tensor, Tensor]:
        pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
        return self._angles_at(pos)

    def _angles_at(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        angle = positions.float()[:, None, None] * self._freq
        return angle.cos(), angle.sin()

    @staticmethod
    def _rotate(x: Tensor, angles: tuple[Tensor, Tensor]) -> Tensor:
        # The draft uses NeoX half-split RoPE, independently of GLM's MLA.
        cos, sin = angles
        real, imag = x.float().chunk(2, dim=-1)
        return torch.cat((real * cos - imag * sin, imag * cos + real * sin), -1).to(x.dtype)

    def _kv(self, x: Tensor, prefix: str, angles: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        k = F.linear(x, self.weights[prefix + "k_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
        v = F.linear(x, self.weights[prefix + "v_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
        return self._rotate(self._norm(k, prefix + "k_norm.weight"), angles), v

    @torch.inference_mode()
    def ingest_tail(self, taps: Mapping[int, Sequence[Tensor]], start: int, stop: int) -> None:
        """Replace the ring with the final whole tiles of a contiguous prefill group."""
        tiles = tuple(zip(*(taps[k] for k in TAP_IDS), strict=True))
        rows = len(tiles[0][0]) if tiles else 0
        first = stop - len(tiles) * rows
        if start != self.end or not start <= first <= stop - self.capacity or stop > self.max_position:
            raise ValueError("Expected a contiguous group covering the complete draft ring")
        if any(x.shape != (rows, self.hidden) for tile in tiles for x in tile):
            raise ValueError("Expected equally sized draft tap tiles")
        # Every earlier slot will be overwritten before a proposal or snapshot.
        # Keep the original GEMM shapes and absolute rotary positions.
        self._oldest = self.end = first
        for j, tile in enumerate(tiles):
            self.ingest(dict(zip(TAP_IDS, tile, strict=True)), first + j * rows)

    @torch.inference_mode()
    def ingest(
        self, taps: Mapping[int, Tensor] | Tensor, start: int | None = None, *, projected: bool = False
    ) -> None:
        """Append committed target rows. An empty cache can import a whole SWA tail."""
        if start is None:
            start = self.end
        if projected:
            if (
                self._replay is None
                or self._replay.ops is None
                or not isinstance(taps, Tensor)
                or taps.ndim != 2
                or taps.shape[1] != self.hidden
                or not 1 <= len(taps) <= BLOCK_SIZE
            ):
                raise ValueError("Expected projected DFlash2 verification rows and Triton replay")
            context, n = taps, len(taps)
        elif isinstance(taps, Mapping):
            rows = [taps[i] for i in TAP_IDS]
            n = len(rows[0])
            if any(t.shape != (n, self.hidden) for t in rows):
                raise ValueError("Expected five equally sized [N,hidden] tap tensors")
            context = torch.cat([row[-self.capacity :] for row in rows], -1)
        else:
            n = len(taps)
            if taps.shape != (n, self.hidden * len(TAP_IDS)):
                raise ValueError("Expected concatenated [N,5*hidden] tap tensor")
            context = taps[-self.capacity :]
        if start < 0 or (start != self.end and (self.end or n < self.history)):
            raise ValueError(f"Non-contiguous DFlash2 context at {start}, expected {self.end}")
        stop = start + n
        if stop > self.max_position:
            raise ValueError("DFlash2 context exceeds maximum position")
        if not n:
            return
        first = stop - len(context)
        context = context.to(device=self.device, dtype=self.dtype)
        if self._replay is not None and n <= BLOCK_SIZE:
            self._replay.ingest(self, context, first, projected=projected)
        else:
            self._ingest_eager(context, first)
        self._oldest = max(self._oldest if self.end else start, stop - self.capacity)
        self.end = stop

    def _ingest_eager(self, context: Tensor, first: int) -> None:
        # Keep projection geometry fixed across all accepted prefix lengths.
        # A one-row GEMV on GB10 otherwise rounds differently from the same
        # row in a verified block, changing the cache after truncate/replay.
        size = len(context)
        if size < BLOCK_SIZE:
            context = F.pad(context, (0, 0, 0, BLOCK_SIZE - size))
        hidden = self._norm(F.linear(context, self.weights["fc.weight"]), "hidden_norm.weight")
        angles = self._angles(first, first + len(hidden))
        slots = self._slots(first, first + size)
        for layer in range(self.layers):
            k, v = self._kv(hidden, f"layers.{layer}.self_attn.", angles)
            self._cache[layer, 0].index_copy_(0, slots, k[:size])
            self._cache[layer, 1].index_copy_(0, slots, v[:size])

    def _prepare(self, x: Tensor, prefix: str, conv=_conv) -> tuple[Tensor, Tensor]:
        delta = F.linear(x, self.weights[prefix + "kernel_projection.weight"])
        delta = delta.reshape(BLOCK_SIZE, 2, 2, self.groups)
        return conv(x, delta[:, 0], self.weights[prefix + "base_kernel"][0]), delta[:, 1]

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, ops=None) -> Tensor:
        # Fold the queries per KV head into the matmul rows, avoiding eight
        # copies of historical keys and values in the PyTorch math fallback.
        groups = self.heads // self.kv_heads
        q = q.reshape(BLOCK_SIZE, self.kv_heads, groups, self.head_dim)
        q = q.transpose(0, 1).reshape(self.kv_heads, BLOCK_SIZE * groups, self.head_dim)
        scores = torch.bmm(q, k.permute(1, 2, 0))
        if ops is None:
            scores = scores.float() * self.head_dim**-0.5
            scores.view(self.kv_heads, BLOCK_SIZE, groups, -1).masked_fill_(mask[None, :, None], -torch.inf)
        else:
            scores = ops.scores(scores)
        out = torch.bmm(scores.softmax(-1).to(v.dtype), v.transpose(0, 1))
        return out.reshape(self.kv_heads, BLOCK_SIZE, -1).transpose(0, 1).reshape(BLOCK_SIZE, -1)

    def _embed(self, tokens: Tensor, embed: Projection) -> Tensor:
        if self.end + BLOCK_SIZE > self.max_position:
            raise ValueError("DFlash2 block exceeds maximum position")
        x = F.embedding(tokens.to(embed.device), embed) if isinstance(embed, Tensor) else embed(tokens)
        if x.shape != (BLOCK_SIZE, self.hidden):
            raise ValueError("Expected embedding output [8,hidden]")
        return x.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def forward(self, tokens: Tensor, embed: Projection) -> Tensor:
        """Normalized draft states for the anchor and all seven mask positions."""
        x = self._embed(tokens, embed)
        angles = self._angles(self.end, self.end + BLOCK_SIZE)
        length = min(self.history, self.end)
        slots = self._slots(self.end - length, self.end)
        # Non-causal within the block. Each query sees at most 2047 prior
        # positions including earlier rows of this block.
        relative = torch.arange(-length, BLOCK_SIZE, device=self.device)
        queries = torch.arange(BLOCK_SIZE, device=self.device)
        mask = relative[None, :] < queries[:, None] - self.history
        return self._decode(x, angles, slots, mask)

    def _qkv(self, layer: int, x: Tensor, angles: tuple[Tensor, Tensor], ops=None):
        if self.sharded and getattr(ops, "draft", None) is not self:
            raise RuntimeError("The compact draft requires its distributed projection workers")
        p = f"layers.{layer}."
        a = p + "self_attn."
        linear, conv = (F.linear, _conv) if ops is None else (ops.linear, ops.conv)
        y = self._norm(x, p + "input_layernorm.weight")
        y, coeff = self._prepare(y, p + "attention_conv.", conv)
        q = linear(y, self.weights[a + "q_proj.weight"]).view(BLOCK_SIZE, self.heads, self.head_dim)
        q = self._rotate(self._norm(q, a + "q_norm.weight"), angles)
        k, v = self._kv(y, a, angles)
        return q, k, v, coeff

    def _post_attention(self, layer: int, x: Tensor, attended: Tensor, coeff: Tensor, ops=None) -> Tensor:
        p = f"layers.{layer}."
        w = self.weights
        linear, conv = (F.linear, _conv) if ops is None else (ops.linear, ops.conv)
        y = linear(attended, w[p + "self_attn.o_proj.weight"])
        x = conv(y, coeff, w[p + "attention_conv.base_kernel"][1], x)
        y = self._norm(x, p + "post_attention_layernorm.weight")
        y, coeff = self._prepare(y, p + "mlp_conv.", conv)
        gate = linear(y, w[p + "mlp.gate_proj.weight"])
        up = linear(y, w[p + "mlp.up_proj.weight"])
        y = linear(F.silu(gate) * up, w[p + "mlp.down_proj.weight"])
        return conv(y, coeff, w[p + "mlp_conv.base_kernel"][1], x)

    def _decode(
        self, x: Tensor, angles: tuple[Tensor, Tensor], slots: Tensor, mask: Tensor, ops=None
    ) -> Tensor:
        for layer in range(self.layers):
            q, k, v, coeff = self._qkv(layer, x, angles, ops)
            if ops is None:
                ck, cv = self._cache[layer].index_select(1, slots).unbind(0)
                k, v = torch.cat((ck, k)), torch.cat((cv, v))
            else:
                k, v = ops.join(self._cache[layer], slots, k, v)
            attended = self._attend(q, k, v, mask, ops)
            x = self._post_attention(layer, x, attended, coeff, ops)
        return self._norm(x, "norm.weight")

    def _proposal_eager(self, anchor: int | Tensor, embed: Projection) -> tuple[Tensor, Tensor]:
        block = torch.full((BLOCK_SIZE,), self.mask_token, device=self.device, dtype=torch.long)
        if isinstance(anchor, Tensor):
            block[:1].copy_(anchor.reshape(1))
        else:
            block[0] = anchor
        return block, self.forward(block, embed)[1:]

    @torch.inference_mode()
    def proposal_hidden(self, anchor: int | Tensor, embed: Projection) -> tuple[Tensor, Tensor]:
        """Return independent [8] block IDs and [7,hidden] rows for an external head."""
        if self._replay is not None and self.end >= self._replay.min_history:
            return self._replay.proposal_hidden(self, anchor, embed)
        return self._proposal_eager(anchor, embed)

    @torch.inference_mode()
    def proposal_select(self, block: Tensor, hidden: Tensor, logits: Tensor, *, confidence=False):
        """Select seven IDs from global [7,vocab] logits and the matching draft rows."""
        if block.shape != (BLOCK_SIZE,) or block.dtype != torch.long:
            raise ValueError("Expected int64 draft block [8]")
        if hidden.shape != (BLOCK_SIZE - 1, self.hidden) or hidden.dtype != self.dtype:
            raise ValueError(f"Expected {self.dtype} draft rows [7,{self.hidden}]")
        if logits.shape != (BLOCK_SIZE - 1, self.vocab) or logits.dtype != self.dtype:
            raise ValueError(f"Expected {self.dtype} global logits [7,{self.vocab}]")
        if any(t.device != self.device for t in (block, hidden, logits)):
            raise ValueError("Proposal inputs must be on the draft device")
        if self._replay is not None and self.end >= self._replay.min_history:
            return self._replay.proposal_select(self, block, hidden, logits, confidence=confidence)
        return greedy_path(*self._score_logits(block, hidden, logits), confidence=confidence)

    @torch.inference_mode()
    def candidates(
        self, anchor: int | Tensor, embed: Projection, lm_head: Projection
    ) -> tuple[Tensor, Tensor]:
        """Return candidate IDs [7,16] and predecessor-conditioned scores [7,16,16]."""
        block, hidden = self._proposal_eager(anchor, embed)
        return self._select(block, hidden, lm_head)

    def _select(
        self, block: Tensor, hidden: Tensor, lm_head: Projection, linear=F.linear
    ) -> tuple[Tensor, Tensor]:
        logits = linear(hidden, lm_head) if isinstance(lm_head, Tensor) else lm_head(hidden)
        if logits.shape != (BLOCK_SIZE - 1, self.vocab):
            raise ValueError("Expected global target logits [7,vocab]")
        return self._score_logits(block, hidden, logits)

    def _score_logits(self, block: Tensor, hidden: Tensor, logits: Tensor) -> tuple[Tensor, Tensor]:
        unary, ids = logits.topk(self.top_k, dim=-1)
        p = "candidate_selector."
        gate = F.linear(hidden, self.weights[p + "hidden_projection.weight"])
        prev = torch.cat((block[:1].expand(1, self.top_k), ids[:-1]))
        preds = self.weights[p + "predecessor_codebook"][prev]
        keys = self.weights[p + "successor_codebook"][ids]
        correction = torch.bmm(preds * gate[:, None], keys.transpose(1, 2))
        return ids, unary.float()[:, None] + correction.float()

    @torch.inference_mode()
    def propose(self, anchor: int | Tensor, embed: Projection, lm_head: Projection) -> Tensor:
        """Seven greedy proposal IDs. The caller verifies [anchor, *proposal]."""
        if self._replay is not None and self.end >= self._replay.min_history and isinstance(lm_head, Tensor):
            return self._replay.propose(self, anchor, embed, lm_head)
        return greedy_path(*self.candidates(anchor, embed, lm_head))
