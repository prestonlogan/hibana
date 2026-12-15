#!/usr/bin/env python3
"""Bit parity and CUDA-event microbenchmarks for the F60 small-M kernels."""
from __future__ import annotations

import importlib
import json
import os
import statistics
import sys
from pathlib import Path

import torch

FP8_MAX = 448.0


def time_gpu(fn, reps: int = 20, trials: int = 5) -> float:
    values = []
    for _ in range(trials):
        fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        torch.cuda.synchronize()
        values.append(start.elapsed_time(end) / reps)
    return statistics.median(values)


def bit_fraction(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.view(torch.uint16) == b.view(torch.uint16)).float().mean().item())


def make_weight(n: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w16 = (torch.randn(n, k, generator=g, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)
    scale = (w16.float().abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    w = (w16.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    return w, scale.contiguous()


def test_gemv() -> dict:
    from hibana.kernels.fp8_gemv_cuda import fp8_gemv_quant_rowwise_cuda, fp8_gemv_quant_rowwise_fast_cuda
    inkling = importlib.import_module("hibana.kernels.inkling")
    shapes = [(2048, 4096), (4096, 2048), (8192, 2048), (12288, 2048), (248320, 2048)]
    rows = []
    max_abs = 0.0
    min_exact = 1.0
    for n, k in shapes:
        w, scale = make_weight(n, k, n * 31 + k)
        for m in (1, 2, 3, 4):
            g = torch.Generator(device="cuda").manual_seed(n + k + m)
            x = torch.randn(m, k, generator=g, device="cuda", dtype=torch.bfloat16)
            ref = fp8_gemv_quant_rowwise_cuda(x, w, scale)
            fast = fp8_gemv_quant_rowwise_fast_cuda(x, w, scale)
            torch.cuda.synchronize()
            diff = (ref.float() - fast.float()).abs()
            row = {
                "shape": [n, k],
                "rows": m,
                "max_abs": float(diff.max().item()),
                "exact_fraction": bit_fraction(ref, fast),
                "stock_ms": time_gpu(lambda: fp8_gemv_quant_rowwise_cuda(x, w, scale)),
                "fast_ms": time_gpu(lambda: fp8_gemv_quant_rowwise_fast_cuda(x, w, scale)),
                "inkling_ms": time_gpu(lambda: inkling.gemv(x, w, scales=scale.reshape(-1))),
            }
            row["fast_speedup"] = row["stock_ms"] / row["fast_ms"]
            row["fast_gain_pct"] = 100.0 * (1.0 - row["fast_ms"] / row["stock_ms"])
            row["inkling_speedup"] = row["stock_ms"] / row["inkling_ms"]
            rows.append(row)
            max_abs = max(max_abs, row["max_abs"])
            min_exact = min(min_exact, row["exact_fraction"])
            print(f"gemv N={n} K={k} M={m} max={row['max_abs']:.3g} exact={row['exact_fraction']:.6f} "
                  f"stock={row['stock_ms']:.4f} fast={row['fast_ms']:.4f} inkling={row['inkling_ms']:.4f}")
        del w, scale
        torch.cuda.empty_cache()
    key_2048 = [r for r in rows if r["shape"] == [2048, 4096]]
    key_8192 = [r for r in rows if r["shape"] == [8192, 2048]]
    out = {
        "rows": rows,
        "max_abs": max_abs,
        "min_exact_fraction": min_exact,
        "parity_pass": max_abs <= 1e-3 and min_exact >= 0.999,
        "gain_2048_min_pct": min(r["fast_gain_pct"] for r in key_2048),
        "gain_2048_mean_pct": statistics.mean(r["fast_gain_pct"] for r in key_2048),
        "gain_8192_min_pct": min(r["fast_gain_pct"] for r in key_8192),
        "gain_8192_mean_pct": statistics.mean(r["fast_gain_pct"] for r in key_8192),
    }
    out["speed_pass"] = out["gain_2048_min_pct"] >= 15.0 and out["gain_8192_min_pct"] >= 10.0
    return out


def test_moe() -> dict:
    from hibana.kernels.qwen4_fp8_moe import qwen4_fp8_moe, pack_fp8_weight
    torch.manual_seed(4)
    dev = "cuda"
    e_count, hidden, inter, topk = 256, 2048, 512, 8
    w13 = pack_fp8_weight((torch.randn(e_count, 2 * inter, hidden, device=dev) / 20).to(torch.float8_e4m3fn)).contiguous()
    w2 = pack_fp8_weight((torch.randn(e_count, hidden, inter, device=dev) / 20).to(torch.float8_e4m3fn)).contiguous()
    s13 = (torch.rand(e_count, 8, 16, device=dev) * 0.01 + 0.001).float().contiguous()
    s2 = (torch.rand(e_count, 16, 4, device=dev) * 0.01 + 0.001).float().contiguous()

    def run(flag: str, x, ids, wts):
        os.environ["HIBANA_MOE_SMALLM_FAST"] = flag
        return qwen4_fp8_moe(x, ids, wts, w13, s13, w2, s2)

    parity_rows = []
    max_abs = 0.0
    min_exact = 1.0
    for m in (1, 2, 3, 4):
        g = torch.Generator(device=dev).manual_seed(900 + m)
        ids = torch.randint(0, e_count, (m, topk), generator=g, device=dev, dtype=torch.int32)
        x = torch.randn(m, hidden, generator=g, device=dev, dtype=torch.bfloat16)
        wts = torch.softmax(torch.randn(m, topk, generator=g, device=dev), dim=1).float().contiguous()
        stock = run("0", x, ids, wts)
        fast = run("1", x, ids, wts)
        torch.cuda.synchronize()
        row = {
            "rows": m,
            "max_abs": float((stock.float() - fast.float()).abs().max().item()),
            "exact_fraction": bit_fraction(stock, fast),
        }
        parity_rows.append(row)
        max_abs = max(max_abs, row["max_abs"])
        min_exact = min(min_exact, row["exact_fraction"])
        print(f"moe parity M={m} max={row['max_abs']:.6g} exact={row['exact_fraction']:.6f}")

    bench_rows = []
    for m, unique in ((2, 12), (3, 14), (4, 17)):
        torch.manual_seed(1000 + m)
        pool = torch.randperm(e_count, device=dev)[:unique]
        ids = pool[torch.arange(m * topk, device=dev) % unique].reshape(m, topk).int().contiguous()
        x = (torch.randn(m, hidden, device=dev) / 3).bfloat16().contiguous()
        wts = torch.softmax(torch.randn(m, topk, device=dev), dim=1).float().contiguous()
        os.environ["HIBANA_MOE_SMALLM_FAST"] = "0"
        stock_fn = lambda: qwen4_fp8_moe(x, ids, wts, w13, s13, w2, s2)
        stock_out = stock_fn()
        stock_ms = time_gpu(stock_fn, reps=20, trials=5)
        os.environ["HIBANA_MOE_SMALLM_FAST"] = "1"
        fast_fn = lambda: qwen4_fp8_moe(x, ids, wts, w13, s13, w2, s2)
        fast_out = fast_fn()
        fast_ms = time_gpu(fast_fn, reps=20, trials=5)
        bytes_active = unique * (2 * inter * hidden + hidden * inter)
        row = {
            "rows": m,
            "unique_experts": unique,
            "max_abs": float((stock_out.float() - fast_out.float()).abs().max().item()),
            "exact": bool(torch.equal(stock_out, fast_out)),
            "stock_ms": stock_ms,
            "fast_ms": fast_ms,
            "delta_pct": 100.0 * (fast_ms / stock_ms - 1.0),
            "saving_40_layers_ms": (stock_ms - fast_ms) * 40.0,
            "stock_effective_gbs": bytes_active / (stock_ms / 1000.0) / 1e9,
            "fast_effective_gbs": bytes_active / (fast_ms / 1000.0) / 1e9,
        }
        bench_rows.append(row)
        print(f"moe bench M={m} unique={unique} exact={row['exact']} stock={stock_ms:.4f} fast={fast_ms:.4f} "
              f"save40={row['saving_40_layers_ms']:.3f}")
    os.environ["HIBANA_MOE_SMALLM_FAST"] = "0"
    del w13, w2, s13, s2
    torch.cuda.empty_cache()
    return {
        "parity_rows": parity_rows,
        "bench_rows": bench_rows,
        "max_abs": max_abs,
        "min_exact_fraction": min_exact,
        "bit_exact_pass": max_abs == 0.0 and min_exact == 1.0,
        "speed_pass": all(r["saving_40_layers_ms"] >= 0.25 for r in bench_rows),
    }


def main() -> int:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        print("SKIP: SM121 CUDA required")
        return 0
    out = {"gemv": test_gemv(), "moe": test_moe()}
    path = os.environ.get("F60_KERNEL_JSON", "/tmp/f60_kernels.json")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
