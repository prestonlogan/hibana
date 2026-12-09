"""HIBANA_COMMIT_FUSED: the fused window commit is bitwise the torch reference (run on a CUDA device)."""
import torch
from hibana.kernels import window_commit as wc

torch.manual_seed(0)
d = "cuda"
for layered in (True, False):
    for b in (1, 2, 4):
        L, n, S, total = 30, 4, 13, 9
        shape = (8192, 3) if layered else (2304, 32)
        src = torch.randn((L, n, S, *shape) if layered else (n, S, *shape), device=d).to(torch.bfloat16)
        dst = torch.randn((L, total, *shape) if layered else (total, *shape), device=d).to(torch.bfloat16)
        for trial in range(20):
            counts = torch.randint(0, S + 1, (b,), device=d)
            slots = torch.randperm(total - 1, device=d)[:b] + 1
            slots = torch.where(counts > 0, slots, torch.zeros_like(slots))  # padded rows share dummy slot 0
            a, r = dst.clone(), dst.clone()
            wc.commit(src, a, slots.to(torch.int64), counts.to(torch.int64), layered)
            wc.reference(src, r, slots.to(torch.int64), counts.to(torch.int64), layered)
            assert torch.equal(a, r), (layered, b, trial)
print("window_commit OK")

# HIBANA_FEEDBACK_ROWS_FUSED: the fused row arithmetic equals the torch sequence
window, pitch = 2048, 2048 + 13
for b in (1, 2, 4):
    for steps in (13, 16):
        for trial in range(50):
            meta = torch.randint(-1, 8, (b, 6), device=d)  # strided columns, as the accept graph passes meta[:, 1] / [:, 2]
            meta[:, 1] = torch.randint(-20, 200000, (b,), device=d) if trial % 2 else torch.randint(-20, 20, (b,), device=d)  # -1: dummy rows
            starts, ring_slots = meta[:, 1], meta[:, 2]
            counts = torch.randint(0, steps + 1, (b,), device=d)
            p, r, g = wc.feedback_rows(starts, ring_slots, counts, steps, window, pitch)
            offsets = torch.arange(steps, device=d)
            positions = starts[:, None] + offsets[None, :]
            valid = offsets[None, :] < counts[:, None]
            slot = torch.where(valid, ring_slots[:, None], torch.zeros_like(ring_slots)[:, None])
            ring = positions % window
            assert torch.equal(p, positions.reshape(-1))
            assert torch.equal(r, (slot * window + ring).reshape(-1))
            assert torch.equal(g, (slot * pitch + ring).reshape(-1))
print("feedback_rows OK")
