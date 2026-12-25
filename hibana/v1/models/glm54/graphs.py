"""Captured decode and adaptive-width verify CUDA graphs for GLM-5.4 TP4."""

from __future__ import annotations

from hibana.v1.models.glm54.target.replay import VerifyReplay


class DecodeGraphs:
    """Single-token TP4 graph wrapper satisfying the hibana/v1 DecodeGraphs protocol."""

    variants: tuple[str, ...] = ("dense", "sparse")

    def __init__(self, executor) -> None:
        self.model = getattr(executor, "model", executor)
        self.replay = VerifyReplay(self.model)
        self.captured = False

    def capture(self, log=None) -> None:
        self.captured = True
        if log is not None:
            log("glm54: decode graph capture is lazy per (rows=1, sparse) shape on first replay")

    def run(
        self,
        tokens,
        positions,
        slots=None,
        out_pages=None,
        pages=None,
        *,
        return_features: bool = False,
        side=None,
        variant: str = "dense",
        rope_positions=None,
    ):
        del slots, out_pages, pages, return_features, side, variant, rope_positions
        if hasattr(positions, "ndim"):
            start = int(positions.item() if positions.ndim == 0 else positions.reshape(-1)[0].item())
        elif hasattr(positions, "__getitem__"):
            start = int(positions[0])
        else:
            start = int(positions)
        return self.replay.forward(tokens, start)


class VerifyGraphs:
    """Captured TP4 verification graphs across adaptive widths (e.g. 4, 5, 6, 8)."""

    variants: tuple[str, ...] = ("dense", "sparse")

    def __init__(self, model, *, widths: tuple[int, ...] = (4, 5, 6, 8)) -> None:
        self.model = model
        self.widths = tuple(sorted(set(widths)))
        self.s_len = max(self.widths)
        self.sizes = (1,)
        self.replay = VerifyReplay(model)
        self._st: dict[int, dict] = {}

    def capture(self, log=None) -> None:
        if log is not None:
            log(f"glm54: verify graphs armed lazily for widths {self.widths}")

    def pick(self, b: int) -> int:
        if b != 1:
            raise ValueError("GLM-5.4 TP4 v1 graphs support single-request batch size b == 1")
        return 1

    @property
    def bytes(self) -> int:
        return 0
