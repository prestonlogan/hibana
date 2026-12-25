"""GLM-5.4 single-stream DFlash2 drafter owned by the glm54 v1 engine."""

from __future__ import annotations

from pathlib import Path

from hibana.v1.models.glm54.draft.dflash2 import (
    BLOCK_SIZE,
    MASK_TOKEN,
    TAP_IDS,
    WINDOW,
    DFlash2,
    greedy_path,
    proposal_logits,
    replay_enabled,
)

__all__ = [
    "BLOCK_SIZE",
    "DFlash2",
    "MASK_TOKEN",
    "TAP_IDS",
    "WINDOW",
    "drafter",
    "greedy_path",
    "proposal_logits",
    "replay_enabled",
    "resolve_dir",
]


def resolve_dir(root: Path, target, override: str | Path | None = None) -> Path:
    """Find the DFlash2 checkpoint on the rank that owns the draft."""
    if override is not None:
        return Path(override).expanduser().resolve()
    local = root / "draft"
    if local.is_dir():
        return local
    from hibana.launch.preflight import snapshot_dir

    repo, revision = target.draft_pin("dflash2")
    snapshot = snapshot_dir(target.cache_root(), repo, revision)
    if snapshot is None:
        raise FileNotFoundError(f"Missing {repo}@{revision} on the draft rank. Set --draft or populate {local}.")
    return snapshot


def drafter(spec, model, context=None, pages: int = 0, pad_rows: int = 0):
    """Return the TP4 DFlash2 drafter attached to the loaded GLM-5.4 model."""
    del spec, context, pages, pad_rows
    return getattr(model, "draft", None)
