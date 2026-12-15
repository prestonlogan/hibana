#!/usr/bin/env python3
"""Bit exactness and CUDA-event timing for dynamic-visible QSA graph top-k."""
from __future__ import annotations

import json
import os
import sys
import time

import torch

SCALE = 128 ** -0.5


def inputs(context: int, rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    total = context
    aux = (torch.randn(total + 8, 2, 128, generator=g, device="cuda") * 1.0).to(torch.bfloat16)
    table = torch.randperm(total + 8, generator=g, device="cuda")[:total].to(torch.int32)
    base = torch.zeros(rows, dtype=torch.int32, device="cuda")
    positions = torch.arange(context - rows, context, dtype=torch.int64, device="cuda")
    q = torch.randn(rows, 4, 128, generator=g, device="cuda").to(torch.bfloat16)
    return q, aux, table, base, positions


def select_with_mode(mode: str, q, aux, table, base, positions, gcap: int):
    from hibana.kernels.qsa.selection import select_pages
    os.environ["HIBANA_QSA_TOPK_CUDA"] = "1" if mode == "cuda" else "0"
    return select_pages(q, aux, table, base, positions, 4, 2048, gcap, SCALE)


def time_gpu(fn, reps: int = 10) -> float:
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


def main() -> int:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        print("SKIP: SM121 CUDA required")
        return 0
    torch.manual_seed(0)
    gcap = 65536
    results = []
    exact = True
    for context in (2052, 4096, 32768, 100000):
        for rows in (2, 4, 8):
            q, aux, table, base, positions = inputs(context, rows, context * 17 + rows)
            stock = select_with_mode("stock", q, aux, table, base, positions, gcap)
            cuda = select_with_mode("cuda", q, aux, table, base, positions, gcap)
            same_pages = torch.equal(stock[0], cuda[0])
            same_counts = torch.equal(stock[1], cuda[1])
            exact = exact and same_pages and same_counts
            stock_ms = time_gpu(lambda: select_with_mode("stock", q, aux, table, base, positions, gcap))
            cuda_ms = time_gpu(lambda: select_with_mode("cuda", q, aux, table, base, positions, gcap))
            row = {
                "context": context,
                "rows": rows,
                "pages_equal": same_pages,
                "counts_equal": same_counts,
                "stock_ms_per_layer": stock_ms,
                "cuda_ms_per_layer": cuda_ms,
                "savings_ms_per_layer": stock_ms - cuda_ms,
                "speedup": stock_ms / cuda_ms if cuda_ms else None,
            }
            results.append(row)
            print(f"ctx={context} M={rows} equal={same_pages and same_counts} stock={stock_ms:.3f} ms cuda={cuda_ms:.3f} ms")
    out = {"pass": exact, "cases": results}
    path = os.environ.get("F59_QSA_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
    if not exact:
        print("FAIL: QSA dynamic-visible top-k mismatch")
        return 1
    print("PASS: QSA dynamic-visible top-k bit exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
