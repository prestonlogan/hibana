import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import triton
import triton.language as tl

from hibana.kernels import leaf_alts


@triton.jit(do_not_specialize=["seed", "offset"])
def _uniforms(out, seed, offset, W, BLOCK_W: tl.constexpr):
    w = tl.arange(0, BLOCK_W)
    tl.store(out + w, tl.rand(seed, offset + w), mask=w < W)


def uniforms(seed, offset, width, device):
    out = torch.empty((1, width), dtype=torch.float32, device=device)
    _uniforms[(1,)](out.view(-1), seed, offset, width, triton.next_power_of_2(width), num_warps=1)
    return out


def draw_reference(probs, support, tokens, seed, rounds, pos, leaves):
    xor = leaf_alts.SEED_XOR_POS1 if pos == 0 else leaf_alts.SEED_XOR_POS2
    seed_x = (int(seed) ^ xor) & ((1 << 63) - 1)
    q0 = probs[:, pos].contiguous()
    s0 = support[:, pos].contiguous()
    y0 = tokens[:, pos].contiguous()
    rng = torch.tensor([[seed_x, leaf_alts.DRAW_STRIDE * int(rounds)]], dtype=torch.int64, device=probs.device)
    return leaf_alts.draw(q0, s0, y0, rng, leaves)


def check_exact(device):
    g = torch.Generator(device=device).manual_seed(5701)
    width = 32
    depths = (4, 10)
    seeds = (1, 2, 15, 16, 17, 32, 11001, 11024, 65536, 65537)
    cases = 0
    for l1, l2 in ((1, 0), (1, 1)):
        for depth in depths:
            probs = torch.rand((1, 2, width), generator=g, device=device, dtype=torch.float32) + 0.001
            support = torch.randperm(300, generator=g, device=device)[:width].to(torch.int64).view(1, 1, width).expand(1, 2, width).contiguous()
            tokens = torch.randint(0, 300, (1, depth), generator=g, device=device, dtype=torch.int64)
            for seed in seeds:
                for rounds in (0, 1, 7):
                    out = torch.zeros((1, l1 + l2), dtype=torch.int64, device=device)
                    leaf_alts.draw_pos12(probs, support, tokens, seed, rounds, l1, l2, out)
                    want0 = draw_reference(probs, support, tokens, seed, rounds, 0, l1)
                    assert torch.equal(out[:, :l1], want0), (l1, l2, depth, seed, rounds, out, want0)
                    seed_x0 = (int(seed) ^ leaf_alts.SEED_XOR_POS1) & ((1 << 63) - 1)
                    u0 = uniforms(seed_x0, leaf_alts.DRAW_STRIDE * int(rounds), width, device)
                    ref0 = leaf_alts.reference(probs[:, 0].contiguous(), support[:, 0].contiguous(), tokens[:, 0].contiguous(), u0, l1)
                    assert torch.equal(out[:, :l1], ref0), (l1, l2, depth, seed, rounds, out, ref0)
                    if l2:
                        want1 = draw_reference(probs, support, tokens, seed, rounds, 1, l2)
                        assert torch.equal(out[:, l1:], want1), (l1, l2, depth, seed, rounds, out, want1)
                        seed_x1 = (int(seed) ^ leaf_alts.SEED_XOR_POS2) & ((1 << 63) - 1)
                        u1 = uniforms(seed_x1, leaf_alts.DRAW_STRIDE * int(rounds), width, device)
                        ref1 = leaf_alts.reference(probs[:, 1].contiguous(), support[:, 1].contiguous(), tokens[:, 1].contiguous(), u1, l2)
                        assert torch.equal(out[:, l1:], ref1), (l1, l2, depth, seed, rounds, out, ref1)
                    cases += 1
    return cases


def check_stalls(device):
    width = 32
    depth = 10
    probs = torch.rand((1, 2, width), device=device, dtype=torch.float32) + 0.001
    support = torch.arange(width, device=device, dtype=torch.int64).view(1, 1, width).expand(1, 2, width).contiguous()
    tokens = torch.arange(depth, device=device, dtype=torch.int64).view(1, depth)
    out = torch.zeros((1, 2), dtype=torch.int64, device=device)
    leaf_alts.draw_pos12(probs, support, tokens, 1, 0, 1, 1, out)
    torch.cuda.synchronize()
    seeds = (1, 2, 3, 15, 16, 17, 31, 32, 33, 11001, 11002, 11003, 11024, 65536, 65552, 999983)
    times = []
    for i, seed in enumerate(seeds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        leaf_alts.draw_pos12(probs, support, tokens, seed, i, 1, 1, out)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {"times_ms": times, "max_ms": max(times), "mean_ms": sum(times) / len(times), "seeds": seeds}


def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    cases = check_exact(device)
    stalls = check_stalls(device)
    assert stalls["max_ms"] < 1.0, stalls
    result = {"status": "pass", "exact_cases": cases, "stall": stalls}
    out = os.environ.get("F57_TEST_OUT")
    if out:
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
