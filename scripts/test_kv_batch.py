"""HIBANA_DRAFT_KV_BATCH: nvfp4_w4a16_tc_tiles over concatenated weights is bitwise the separate launches (CUDA)."""
import os
import torch
os.environ.setdefault("HIBANA_FLASHNEXT_TRUNK", "nvfp4")
from hibana.kernels.nvfp4_tc import pack_weight_mma, nvfp4_w4a16_tc, nvfp4_w4a16_tc_tiles

torch.manual_seed(0)
d = "cuda"
layers, n, k = 5, 512, 2048
packs = []
for l in range(layers):
    w = (torch.randn(n, k, device=d) * (0.02 * (l + 1))).to(torch.bfloat16)
    gs = (2688.0 / w.float().abs().amax().clamp_min(1e-12)).reshape(1)
    _, _, wp, sp = pack_weight_mma(w, gs)
    packs.append((wp, sp, (1.0 / gs).reshape(1)))
wcat = torch.cat([p[0].view(-1) for p in packs]); scat = torch.cat([p[1].view(-1) for p in packs])
tiles = torch.cat([p[2].float().expand(n // 16) for p in packs]).contiguous()
for m in (1, 3, 6, 8, 9, 13, 16):
    x = torch.randn(m, k, device=d).to(torch.bfloat16)
    ref = torch.cat([nvfp4_w4a16_tc(x, p[0], p[1], p[2], n) for p in packs], dim=1)
    got = nvfp4_w4a16_tc_tiles(x, wcat, scat, tiles, layers * n)
    assert torch.equal(ref, got), (m, (ref.float() - got.float()).abs().max().item())
print("kv_batch OK")
