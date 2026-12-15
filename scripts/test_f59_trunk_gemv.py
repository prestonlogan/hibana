#!/usr/bin/env python3
"""Accuracy and CUDA-event timing for inkling.gemv on rowwise FP8 trunk matrices."""
from __future__ import annotations

import json
import os
import sys

import torch

FP8_MAX = 448.0


def time_gpu(fn, reps: int = 20) -> float:
    fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def make_weight(n: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w16 = (torch.randn(n, k, generator=g, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)
    scale = (w16.float().abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    w = (w16.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    return w, scale.contiguous()


def reference(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    deq = w.float() * scale.float()
    return (x.float() @ deq.T).to(torch.bfloat16)


def main() -> int:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        print("SKIP: SM121 CUDA required")
        return 0
    from hibana.kernels import inkling
    from hibana.kernels.fp8_gemv_cuda import fp8_gemv_quant_rowwise_cuda

    shapes = [(2048, 4096), (4096, 2048), (8192, 2048), (12288, 2048), (248320, 2048)]
    rows_out = []
    all_closer = True
    for n, k in shapes:
        w, scale = make_weight(n, k, n * 31 + k)
        for m in (1, 2, 3, 4):
            g = torch.Generator(device="cuda").manual_seed(n + k + m)
            x = torch.randn(m, k, generator=g, device="cuda", dtype=torch.bfloat16)
            ref = reference(x, w, scale)
            old = fp8_gemv_quant_rowwise_cuda(x, w, scale)
            new = inkling.gemv(x, w, scales=scale.reshape(-1))
            old_err = (old.float() - ref.float()).abs()
            new_err = (new.float() - ref.float()).abs()
            old_ms = time_gpu(lambda: fp8_gemv_quant_rowwise_cuda(x, w, scale))
            new_ms = time_gpu(lambda: inkling.gemv(x, w, scales=scale.reshape(-1)))
            row = {
                "shape": [n, k],
                "rows": m,
                "old_max_err": float(old_err.max()),
                "new_max_err": float(new_err.max()),
                "old_mean_err": float(old_err.mean()),
                "new_mean_err": float(new_err.mean()),
                "old_ms": old_ms,
                "inkling_ms": new_ms,
                "speedup": old_ms / new_ms if new_ms else None,
                "time_delta_pct": 100.0 * (new_ms - old_ms) / old_ms,
            }
            rows_out.append(row)
            closer = row["new_mean_err"] <= row["old_mean_err"]
            all_closer = all_closer and closer
            print(f"N={n} K={k} M={m} mean_err {row['new_mean_err']:.6g} vs {row['old_mean_err']:.6g}, "
                  f"time {new_ms:.4f} vs {old_ms:.4f} ms")
        del w, scale
        torch.cuda.empty_cache()

    w, scale = make_weight(12288, 2048, 122888)
    x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16)
    w1, w2 = w[:8192].contiguous(), w[8192:].contiguous()
    s1, s2 = scale[:8192].reshape(-1).contiguous(), scale[8192:].reshape(-1).contiguous()
    fused = inkling.gemv(x, w, scales=scale.reshape(-1))
    sep1 = inkling.gemv(x, w1, scales=s1)
    sep2 = inkling.gemv(x, w2, scales=s2)
    fused_exact = torch.equal(fused[:, :8192], sep1) and torch.equal(fused[:, 8192:], sep2)
    fused_ms = time_gpu(lambda: inkling.gemv(x, w, scales=scale.reshape(-1)))

    def separate():
        inkling.gemv(x, w1, scales=s1)
        inkling.gemv(x, w2, scales=s2)

    separate_ms = time_gpu(separate)
    fusion = {
        "exact_rows": fused_exact,
        "fused_ms": fused_ms,
        "separate_ms": separate_ms,
        "savings_ms": separate_ms - fused_ms,
        "speedup": separate_ms / fused_ms if fused_ms else None,
    }
    print(f"fused 12288 exact={fused_exact} fused={fused_ms:.4f} ms separate={separate_ms:.4f} ms")
    out = {"pass": bool(all_closer and fused_exact), "rows": rows_out, "fused_qkvz": fusion}
    path = os.environ.get("F59_GEMV_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
    if not all_closer:
        print("FAIL: inkling.gemv is not closer to the BF16 dequant reference")
        return 1
    if not fused_exact:
        print("FAIL: fused qkvz rows differ from separate rows")
        return 1
    print("PASS: inkling.gemv accuracy and fused qkvz exactness")
    return 0


if __name__ == "__main__":
    sys.exit(main())
