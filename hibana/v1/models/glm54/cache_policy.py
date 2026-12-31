"""Where GLM-5.4 requests leave resumable state.

What it caches:
- 78 compressed BF16 MLA KV prefix banks [capacity, 576] (87.75 KiB/tok on ranks 0, 1, 3;
  93.08 KiB/tok on rank 2 including 21 DSA indexer key+scale banks).
- 28 cycle-1 recurrent sliding window rings [1024, 576] (31.6 MiB/rank fixed).
- DFlash2 2,048-slot ring KV cache on rank 3.
"""

from __future__ import annotations

from hibana.v1.contract import CachePolicy


class Glm54Cache(CachePolicy):
    grid = 512  # matches GLM-5.4's 512-row prefill tile and grouped MoE boundary

    @staticmethod
    def snapshot_windows(model, cursor: int):
        from hibana.v1.models.glm54.target.window import snapshot_windows

        return snapshot_windows(model, cursor)

    @staticmethod
    def restore_windows(model, state) -> None:
        from hibana.v1.models.glm54.target.window import restore_windows

        restore_windows(model, state)
