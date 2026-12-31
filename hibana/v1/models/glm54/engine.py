"""GLM-5.4-NVFP4 + DFlash2 on four Sparks (TP4 over 2x200G RoCE ring): v1 engine entry point."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

from hibana.v1.contract import Engine
from hibana.v1.models.glm54.cache_policy import Glm54Cache
from hibana.v1.models.glm54.draft import BLOCK_SIZE, drafter, resolve_dir
from hibana.v1.models.glm54.graphs import DecodeGraphs
from hibana.v1.models.glm54.round import Glm54Round
from hibana.v1.models.glm54.target.config import STOP_TOKEN_IDS
from hibana.v1.models.glm54.target.redistribute import OUTPUT_RANK
from hibana.v1.models.glm54.target.window import MAX_CHUNK, RING_SLOTS


def load(target, snap: Path, log=print, *, capacity: int | None = None, dflash: bool = True, draft_dir: str | Path | None = None):
    """Load GLM-5.4-NVFP4 (+ DFlash2 draft on rank 3) onto the TP4 RoCE ring."""
    from hibana.v1.models.glm54.target import fabric
    from hibana.v1.models.glm54.target.tensor_parallel import TensorParallel

    # The prefill router requires FP32 accumulation without TF32 rounding.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cap = int(capacity or getattr(target, "max_position_embeddings", 17408))
    rank = fabric.init(pipeline=False)
    draft = resolve_dir(snap, target, draft_dir) if dflash and rank == OUTPUT_RANK else None
    log(f"loading glm54 TP4 rank={rank} from {snap} (capacity={cap}, dflash={dflash})")
    fabric.init_prefill("before")
    model = TensorParallel(snap, cap, dflash=dflash, draft_dir=draft)
    model.weights_identity = f"{target.model_id}@{target.model_revision}"
    fabric.init_prefill("after")
    return model


ENGINE = Engine("glm54", load, drafter, Glm54Round, DecodeGraphs, Glm54Cache())


def prefill_spans(length: int, chunk: int, tile: int | None, join_tail: bool):
    """Yield [start, end) runs, preserving small verifier-shaped tails."""
    if chunk < 1 or (tile is not None and (tile < 1 or chunk % tile)):
        raise ValueError("Expected a positive chunk and, if tiled, a multiple of the tile size")
    start = 0
    while start < length:
        rows = min(chunk, length - start)
        if tile and rows > tile:
            # Verifier widths use query sharding and dedicated MoE kernels.
            extra = rows % tile
            if not join_tail or extra <= BLOCK_SIZE or rows < 2 * tile:
                rows -= extra
        yield start, start + rows
        start += rows


class Glm54Engine:
    """Single-request prefill, prefix restoration and generation through the v1 round."""

    def __init__(self, model, *, chunk=512):
        self.model = model
        self.rank, self.device = model.rank, model.device
        self.chunk = chunk
        if chunk < 1:
            raise ValueError("Prefill chunks must be positive")
        tile = getattr(model, "prefill_tile", None)
        self.prefill_tile = tile if tile and chunk > tile and chunk % tile == 0 else None
        tail = os.environ.get("GLM54_PREFILL_TAIL", "separate")
        if tail not in ("separate", "join"):
            raise ValueError("Expected GLM54_PREFILL_TAIL=separate or join")
        self.join_tail = tail == "join"
        if (
            not self.prefill_tile
            and os.environ.get("GLM54_WINDOW") == "ring"
            and model.capacity > RING_SLOTS
            and chunk > MAX_CHUNK
        ):
            raise ValueError(f"GLM54_WINDOW=ring requires a prefill chunk of at most {MAX_CHUNK}")
        self.round = ENGINE.round(model)
        self.speculate = self.round.speculate
        self.prefix = None
        self.window_state = None
        self.prompt_state = None
        self.prime_replay = os.environ.get("GLM54_PRIME_REPLAY", "0") == "1"
        if os.environ.get("GLM54_REPLAY", "0") == "1":
            self.round.capture_graphs()
        elif self.prime_replay:
            raise ValueError("GLM54_PRIME_REPLAY=1 requires GLM54_REPLAY=1")

    def _prime(self, input_ids, *, should_stop=None):
        """Keep at most L-1 KV entries. The last prompt token always runs.

        This follows SGLang's prefix lookup and keeps TTFT and the consistency
        check meaningful on a hit. Neither cached logits nor answers are reused.
        """
        model = self.model
        prefix = input_ids[:-1]
        hit = prefix == self.prefix
        if hit:
            ENGINE.cache_policy.restore_windows(model, self.window_state)
            cached = len(prefix)
            if model.draft is not None:
                model.draft.restore(self.prompt_state)
        else:
            cached = 0
            self.prefix = None
            if model.draft is not None:
                model.draft.reset()
            tokens = torch.tensor(prefix, device=self.device, dtype=torch.long)
            for start, end in prefill_spans(len(tokens), self.chunk, self.prefill_tile, self.join_tail):
                if should_stop is not None and should_stop():
                    return None, 0
                ids = tokens[start:end]
                if self.prefill_tile and len(ids) > self.prefill_tile:
                    model.prefill(ids, start)
                else:
                    result = model.forward(ids, start, last_only=True)
                    if model.draft is not None:
                        model.draft.ingest(result[1], start)
            if model.draft is not None:
                self.prompt_state = model.draft.snapshot()
            self.prefix = list(prefix)
        if not hit:
            self.window_state = ENGINE.cache_policy.snapshot_windows(model, len(prefix))
        ids = torch.tensor(input_ids[-1:], device=self.device, dtype=torch.long)
        if self.prime_replay:
            # A one-row graph returns exactly the final row. The prompt
            # position, token embedding, KV write and logits are all live.
            result = self.round.graphs.replay.forward(ids, len(prefix))
        else:
            result = model.forward(ids, len(prefix), last_only=True)
        if model.draft is not None:
            model.draft.ingest(result[1], len(prefix))
        data = [int(result[0][0])] + [0] * (BLOCK_SIZE - 1) if self.rank == OUTPUT_RANK else None
        return self.round.broadcast_packet(data)[0], cached

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        max_new_tokens,
        emit,
        *,
        stop_at_eos=False,
        stop_token_ids=None,
        should_stop=None,
        on_prime=None,
    ):
        if not input_ids or max_new_tokens <= 0 or self.chunk <= 0:
            raise ValueError("Prompt, token limit and prefill chunk must be positive")
        if len(input_ids) > self.model.capacity:
            raise ValueError(f"Prompt length {len(input_ids)} exceeds KV capacity {self.model.capacity}")
        eos_ids = STOP_TOKEN_IDS if stop_token_ids is None else frozenset(stop_token_ids)
        anchor, cached = self._prime(input_ids, should_stop=should_stop)
        if on_prime is not None:
            on_prime(cached)
        if anchor is None:
            return {"cached_tokens": cached, "verify_steps": 0, "drafted_tokens": 0,
                    "accepted_tokens": 0, "emitted_tokens": 0, "decode_seconds": 0.0}
        emit(anchor)
        produced, cursor = 1, len(input_ids)
        rounds = drafted = accepted = 0
        decode_t0 = time.perf_counter()
        while produced < max_new_tokens and cursor < self.model.capacity and not (stop_at_eos and anchor in eos_ids):
            if should_stop is not None and should_stop():
                break
            max_rows = self.model.capacity - cursor
            block, step_width = self.round.step(anchor, cursor, max_rows=max_rows)
            block = block[: max_new_tokens - produced]
            if stop_at_eos:
                for j, token in enumerate(block):
                    if token in eos_ids:
                        block = block[: j + 1]
                        break
            if step_width >= 2:
                rounds += 1
                drafted += step_width - 1
                accepted += len(block) - 1
            emit(block)
            cursor += len(block)
            produced += len(block)
            anchor = block[-1]
        return {
            "cached_tokens": cached,
            "verify_steps": rounds,
            "drafted_tokens": drafted,
            "accepted_tokens": accepted,
            "emitted_tokens": produced - 1,
            "decode_seconds": time.perf_counter() - decode_t0 if rounds else 0.0,
        }
