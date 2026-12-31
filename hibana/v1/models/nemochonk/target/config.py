"""The checkpoint's fixed facts and its layers. No torch: the launcher reads this module."""

from __future__ import annotations

from dataclasses import dataclass

STOP_TOKENS = (2,)
EFFORTS = {"minimal": "low", "low": "low", "medium": "low", "high": "high", "xhigh": "max", "max": "max"}
INDEXER_NORM_EPS = 1e-6
PAGE_AUX_BYTES = 132  # a token's index key: 128 FP8 values and their FP32 scale
ACTIVATION_TANH_CLAMP_SCALE = 16.0
WEIGHT_LOAD_PEAK_BYTES = 74 * 2**30  # MemAvailable the load takes: the weights with their packed copies, and a block being packed
NUM_RESIDUAL_STREAMS, WIDE_RESIDUAL_MAX_FORGET = 3, 0.1


@dataclass(frozen=True)
class BlockSpec:
    """One decoder block: a mixer and, in most, the feed-forward layer after it."""

    index: int
    attention: bool  # sparse attention, else the recurrent mixer
    mixer: int  # the N of its weights' `layers.N`
    ffn: str  # none, dense or moe
    ffn_layer: int | None


def blocks(pattern: str) -> tuple[BlockSpec, ...]:
    """`hybrid_layer_pattern`: M or * starts a block, - or E adds its feed-forward layer. An expert layer's weights share
    the mixer's number, a dense one's have their own."""
    out: list[BlockSpec] = []
    for i, symbol in enumerate(pattern):
        if symbol in "M*":
            following = pattern[i + 1:i + 2]
            ffn = {"-": "dense", "E": "moe"}.get(following, "none")
            out.append(BlockSpec(len(out), symbol == "*", i, ffn, {"dense": i + 1, "moe": i}.get(ffn)))
        elif symbol not in "-E" or not i or pattern[i - 1] not in "M*":
            raise ValueError(f"unexpected {symbol!r} at {i} in {pattern!r}")
    return tuple(out)
