"""HIBANA_NVFP4_TC_1N_MAXN: the one-tile kernel's outputs are bitwise the two-tile kernel's (N = 2048, any K)."""
import os
import torch
from hibana.kernels.nvfp4_tc import pack_weight_mma, nvfp4_w4a16_tc, nvfp4_w4a16_tc_silu_mul

torch.manual_seed(0)
dev = "cuda"
ok = True
for N, K in [(2048, 2048), (2048, 4096), (2048, 1024), (1536, 4096), (2048, 512)]:
    w = (torch.randn(N, K, device=dev) * 0.05).bfloat16()
    gs = (448.0 * 6.0 / w.float().abs().max()).reshape(1)
    _, _, wp, sp = pack_weight_mma(w, gs)
    inv = (1.0 / gs).float().to(dev)
    for M in (1, 3, 4, 5, 8, 9, 13, 16):
        x = (torch.randn(M, K, device=dev)).bfloat16()
        gu = (torch.randn(M, 2 * K, device=dev)).bfloat16()
        outs = {}
        for mx in ("1024", "2048"):
            os.environ["HIBANA_NVFP4_TC_1N_MAXN"] = mx
            outs[mx] = (nvfp4_w4a16_tc(x, wp, sp, inv, N), nvfp4_w4a16_tc_silu_mul(gu, wp, sp, inv, N))
        torch.cuda.synchronize()
        eq = all(torch.equal(a, b) for a, b in zip(outs["1024"], outs["2048"]))
        ok &= eq
        if not eq:
            print(f"N={N} K={K} M={M} DIFF {(outs['1024'][0].float() - outs['2048'][0].float()).abs().max().item()}")
print("PASS" if ok else "FAIL")
