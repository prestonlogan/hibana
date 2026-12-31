"""Which snapshots a prefill forward places (`Executor._checkpoint_positions`, with the grid as an argument)."""

from __future__ import annotations


def place(req, start: int, end: int, grid: int) -> list[tuple[int, bool]]:
    """(position, spare) in slot allocation order: the message boundary and the prompt's last chunk end first, then the
    branching point, then a spare chunk end. A position inside the forward sits on its grid; a chunk's end is copied
    from the request's slot after the forward."""
    n = req.prefill_len
    targets = [(rank, t) for rank, t in ((0, req.params.message_boundary), (1, req.branching_seqlen)) if 0 < t < n]
    points: dict[int, tuple[bool, int]] = {}  # position -> (spare, allocation rank)

    def put(position: int, spare: bool, rank: int) -> None:
        old = points.get(position, (spare, rank))
        points[position] = (old[0] and spare, min(old[1], rank))

    for rank, target in targets:
        if start <= target < end and (p := start + (target - start) // grid * grid) > start:
            put(p, False, rank)
    if end >= n:
        if (p := start + (n - 1 - start) // grid * grid) > start:
            put(p, False, 0)
    else:  # not spare when the next forward would have to place a wanted point at its own start
        needed = n - end <= grid or any(end <= t < end + grid for _, t in targets)
        put(end, not needed, 0 if needed else 2)
    return [(p, spare) for p, (spare, _) in sorted(points.items(), key=lambda item: (item[1][1], -item[0]))]
