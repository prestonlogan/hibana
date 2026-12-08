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
